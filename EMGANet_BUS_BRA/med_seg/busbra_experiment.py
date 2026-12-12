"""Full-data pilot/training, smoke, evaluation and prediction (checkpoint schema 2).

Train and validation are separate phases. Scientific identity excludes storage,
logging and stop controls. Old schema-1 demo runs require their original archive.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from busbra_data import load_splits, prepare_selection, read_csv, select_training_rows, sha256, write_csv
from busbra_run import (atomic_json, read_json, ensure_run_dir, load_index, indexed_path,
                        checkpoint_due, publish_checkpoint, reconcile_history)

CODE_ROOT = Path(__file__).resolve().parents[1]


def source_hash():
    digest = hashlib.sha256()
    for p in sorted((CODE_ROOT / 'med_seg').rglob('*.py')):
        digest.update(str(p.relative_to(CODE_ROOT)).encode())
        digest.update(p.read_bytes())
    digest.update((CODE_ROOT / 'requirements-colab.txt').read_bytes())
    return digest.hexdigest()


def profile(args):
    """Only experiment-defining settings; not paths/checkpoint or session controls."""
    return {'schema_version': 2, 'train_mode': args.train_mode, 'run_kind': args.run_kind,
            'batch_size': args.batch_size, 'val_batch_size': args.val_batch_size,
            'learning_rate': args.learning_rate, 'weight_decay': args.weight_decay,
            'epochs': args.epochs, 'seed': args.seed, 'input_size': 256,
            'loss': args.loss, 'dice_smoothing': 1e-6 if args.loss == 'ce_dice_v1' else None,
            'scheduler': 'original_CosOneCycle_up_rate_0', 'amp': False,
            'num_workers': 0, 'initialization': 'original_random'}


def identity(args):
    return {'profile': profile(args), 'source_sha256': source_hash(),
            'manifest_sha256': sha256(args.data_root/'manifest.csv'),
            'selected_csv_sha256': sha256(args.run_dir/'selected_train.csv')}


def dependencies():
    global torch, np, pd, DataLoader, CrackData, train_transforms, test_transforms
    global CosOneCycle, dropblock_step, objective
    import torch
    import numpy as np
    import pandas as pd
    from torch.utils.data import DataLoader
    from dataset import CrackData
    from util.transforms import train_transforms, test_transforms
    from util.common import CosOneCycle
    from models.block.Drop import dropblock_step
    from busbra_objectives import objective


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device_for(args):
    dev = torch.device(args.device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Select a Colab GPU runtime; no CPU fallback for demo training.')
    if args.command == 'train' and dev.type != 'cuda':
        raise ValueError('Training requires a Colab CUDA GPU. CPU is for smoke debugging only.')
    return dev


def model_for(device):
    from models.seg_model import Seg_Detection
    # Keep the original active/inactive modules and initialization order.
    model = Seg_Detection(SimpleNamespace(backbone='swinv2_128', neck='fpn+aspp+fuse+drop', head='fcn', pretrain=''))
    return model.to(device)


def loader_for(rows, root, batch_size, training=False, generator=None):
    frame = pd.DataFrame(rows).copy()
    for key in ('images', 'masks'):
        frame[key] = [str(root / p) for p in frame[key]]
    dataset = CrackData(frame, train_transforms if training else test_transforms)
    return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                      num_workers=0, generator=generator, drop_last=False)


def check_batch(images, masks):
    if images.ndim != 4 or images.shape[1:] != (3, 256, 256):
        raise ValueError(f'Unexpected image shape {images.shape}')
    if masks.shape != (images.shape[0], 256, 256):
        raise ValueError(f'Unexpected mask shape {masks.shape}')
    if not torch.isfinite(images).all() or not torch.all((masks == 0) | (masks == 1)):
        raise ValueError('Nonfinite images or nonbinary targets')


def status(args, phase, epoch=0, batch=0, batches=0, **extra):
    index = load_index(args.run_dir)
    persisted = next((r['epoch'] for r in reversed(index['saved']) if r['file'] == index['latest']), 0)
    atomic_json(args.run_dir/'status.json', {
        'phase': phase, 'epoch': epoch, 'batch': batch, 'batches': batches,
        'attempt_id': args.attempt_id, 'updated_unix': time.time(),
        'last_persisted_epoch': persisted, **extra})


def run_pass(model, loader, device, args, optimizer=None, epoch=0, max_batches=None, exhaustive=False):
    """Shared accumulation; train_one_epoch and validate define public phases."""
    training = optimizer is not None
    model.train(training)
    totals = [0, 0, 0, 0]  # tn, fp, fn, tp
    loss_sum, count, per_image = 0.0, 0, []
    phase = 'train' if training else 'validation'
    batches = min(len(loader), max_batches) if max_batches else len(loader)
    with torch.set_grad_enabled(training):
        for index, (images, masks) in enumerate(loader):
            check_batch(images, masks)
            images, masks = images.float().to(device), masks.long().to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if logits.shape != (images.shape[0], 2, 256, 256):
                raise RuntimeError('Invalid model output shape')
            if exhaustive and not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite logits')
            loss = objective(logits, masks, device, args.loss)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss; no optimizer update performed')
            if training:
                loss.backward()
                if exhaustive or (args.check_gradients_every and (index+1) % args.check_gradients_every == 0):
                    gradients = [p.grad for p in model.parameters() if p.grad is not None]
                    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                        raise RuntimeError('Missing or nonfinite gradients')
                    if not any(torch.count_nonzero(g).item() for g in gradients):
                        raise RuntimeError('All gradients are zero')
                optimizer.step()
            actual, predicted = masks == 1, logits.detach().argmax(1) == 1
            # One batched transfer instead of synchronizing for each image/count.
            counts = torch.stack([(~actual & ~predicted).sum((1, 2)),
                                  (~actual & predicted).sum((1, 2)),
                                  (actual & ~predicted).sum((1, 2)),
                                  (actual & predicted).sum((1, 2))], dim=1).cpu().tolist()
            for tn, fp, fn, tp in counts:
                for i, v in enumerate((tn, fp, fn, tp)):
                    totals[i] += v
                per_image.append({'dice': 2*tp/max(2*tp+fp+fn, 1), 'iou': tp/max(tp+fp+fn, 1)})
            loss_sum += float(loss.detach())*images.shape[0]
            count += images.shape[0]
            if index == 0 or (index+1) % args.log_every == 0 or index+1 == batches:
                print(f'{phase} epoch {epoch}/{args.epochs} batch {index+1}/{batches} loss {float(loss.detach()):.5f}', flush=True)
                status(args, phase, epoch, index+1, batches)
            if index+1 >= batches:
                break
    if count == 0:
        raise ValueError('Empty loader')
    tn, fp, fn, tp = totals
    return {'loss': loss_sum/count, 'images': count, 'dice': 2*tp/max(2*tp+fp+fn, 1),
            'iou': tp/max(tp+fp+fn, 1), 'miou': (tp/max(tp+fp+fn, 1)+tn/max(tn+fp+fn, 1))/2,
            'mean_image_dice': sum(p['dice'] for p in per_image)/count,
            'mean_image_iou': sum(p['iou'] for p in per_image)/count}, per_image


def train_one_epoch(model, loader, device, optimizer, args, epoch):
    return run_pass(model, loader, device, args, optimizer, epoch)[0]


def validate(model, loader, device, args, epoch=0, exhaustive=False):
    """Full ground-truth evaluation, distinct from image-only predict_batch."""
    with torch.inference_mode():
        return run_pass(model, loader, device, args, epoch=epoch, exhaustive=exhaustive)


def rng_state(generator):
    ns = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': [ns[0], ns[1].tolist(), int(ns[2]), int(ns[3]), float(ns[4])],
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'loader': generator.get_state()}


def restore_rng(state, generator):
    random.setstate(state['python'])
    ns = state['numpy']
    np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), int(ns[2]), int(ns[3]), float(ns[4])))
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
    generator.set_state(state['loader'])


def environment():
    import torchvision
    from importlib.metadata import version
    packages = ['timm', 'einops', 'dropblock', 'thop', 'pytorch-wavelets',
                'PyWavelets', 'numpy', 'pandas', 'Pillow', 'opencv-python-headless',
                'matplotlib', 'seaborn', 'tqdm', 'scipy']
    return {'packages': {name: version(name) for name in packages}, 'python': sys.version, 'torch': str(torch.__version__),
            'torchvision': str(torchvision.__version__), 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None}


def snapshot(model, optimizer, scheduler, epoch, best, history, args, generator):
    return {'format_version': 2, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'epoch': epoch, 'best_dice': best,
            'history': history, 'identity': identity(args), 'rng': rng_state(generator),
            'environment': environment()}


def assert_state_equal(actual, expected, label='state'):
    """Exact restored tensor/container equality, before any further computation."""
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or actual.dtype != expected.dtype or not torch.equal(actual.detach().cpu(), expected.detach().cpu()):
            raise AssertionError(f'{label}: restored tensor differs')
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise AssertionError(f'{label}: keys differ')
        for key in expected:
            assert_state_equal(actual[key], expected[key], f'{label}.{key}')
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise AssertionError(f'{label}: lengths differ')
        for index, (x, y) in enumerate(zip(actual, expected)):
            assert_state_equal(x, y, f'{label}[{index}]')
    elif actual != expected:
        raise AssertionError(f'{label}: restored scalar differs')


def compare_replay(expected, actual):
    """Strict loss/head checks; bounded CUDA-compute variation in probe logits.

    Interpolation backward on CUDA can be nondeterministic even with deterministic
    cuDNN convolutions. Near-zero logits make relative error misleading. Exact
    checkpoint-state checks remain separate and are never relaxed.
    """
    torch.testing.assert_close(expected[0], actual[0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(expected[1], actual[1], rtol=1e-4, atol=1e-5)
    logits_a, logits_b = expected[2], actual[2]
    prob_a, prob_b = logits_a.softmax(1)[:, 1], logits_b.softmax(1)[:, 1]
    diagnostics = {
        'loss_absolute_difference': abs(expected[0]-actual[0]),
        'head_max_absolute_difference': float((expected[1]-actual[1]).abs().max()),
        'logits_max_absolute_difference': float((logits_a-logits_b).abs().max()),
        'foreground_probability_max_absolute_difference': float((prob_a-prob_b).abs().max()),
        'argmax_disagreement_fraction': float((logits_a.argmax(1) != logits_b.argmax(1)).float().mean()),
        'logits_rtol': 1e-4, 'logits_atol': 1e-3,
        'probability_rtol': 1e-4, 'probability_atol': 1e-4,
    }
    print('Replay numerical diagnostics: '+json.dumps(diagnostics), flush=True)
    torch.testing.assert_close(logits_a, logits_b, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(prob_a, prob_b, rtol=1e-4, atol=1e-4)
    return diagnostics


def restore_checkpoint(path, model, optimizer, scheduler, args, generator, device, verify_exact=False):
    value = torch.load(path, map_location='cpu', weights_only=True)
    if value.get('format_version') != 2:
        raise ValueError('Legacy checkpoint: use the original demo archive; schema-2 starts a new run')
    if value['identity'] != identity(args):
        raise ValueError('Checkpoint code, profile or selected data differs; restore original setup')
    model.load_state_dict(value['model'], strict=True)
    optimizer.load_state_dict(value['optimizer'])
    scheduler.load_state_dict(value['scheduler'])
    from models.block.Drop import DropBlock
    model.neck.drop = DropBlock(rate=0.15, size=7, step=30)
    for _ in range(value['epoch']+1):
        dropblock_step(model)
    restore_rng(value['rng'], generator)
    if verify_exact:
        assert_state_equal(model.state_dict(), value['model'], 'model')
        assert_state_equal(optimizer.state_dict(), value['optimizer'], 'optimizer')
        assert_state_equal(scheduler.state_dict(), value['scheduler'], 'scheduler')
        assert_state_equal(rng_state(generator), value['rng'], 'rng')
    return value


def check_selection(args, splits):
    expected = select_training_rows(splits['train'], args.train_mode, args.seed)
    if read_csv(args.run_dir/'selected_train.csv') != expected:
        raise ValueError('Frozen selection differs from requested mode/seed; use a new run directory')
    return expected


def runtime_setup(args):
    splits = load_splits(args.data_root, verify_hashes=True)
    rows = check_selection(args, splits)
    dependencies()
    seed_all(args.seed)
    device = device_for(args)
    model = model_for(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = CosOneCycle(optimizer, max_lr=args.learning_rate, epochs=args.epochs, up_rate=0)
    generator = torch.Generator().manual_seed(args.seed)
    return splits, rows, device, model, optimizer, scheduler, generator


def check_smoke(args):
    report = read_json(args.run_dir/'smoke_passed.json')
    if not report.get('passed') or not report.get('gpu_tested') or report.get('identity') != identity(args):
        raise ValueError('A successful matching GPU smoke test is required')
    return report


def smoke(args):
    atomic_json(args.run_dir/'smoke_passed.json', {'passed': False})
    splits, rows, device, model, optimizer, scheduler, generator = runtime_setup(args)
    start = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    checks = []
    for batch in sorted({1, args.batch_size, max(1, args.batch_size-1)}):
        metrics, _ = run_pass(model, loader_for(rows[:batch], args.data_root, batch, True, generator),
                              device, args, optimizer, max_batches=1, exhaustive=True)
        checks.append({'batch_size': batch, **metrics})
    val_rows = splits['val'][:max(2, args.val_batch_size)]
    validation, _ = validate(model, loader_for(val_rows, args.data_root, args.val_batch_size), device, args, exhaustive=True)
    scheduler.step()
    dropblock_step(model)
    # Diagnostic state stays local; it is never a training recovery point.
    smoke_storage = tempfile.TemporaryDirectory(prefix='emganet_smoke_')
    path = Path(smoke_storage.name)/'smoke.pt'
    torch.save(snapshot(model, optimizer, scheduler, 0, validation['dice'], [], args, generator), path)
    probe = next(iter(loader_for(val_rows[:1], args.data_root, 1)))[0].float().to(device)
    model.eval()
    with torch.inference_mode():
        before = model(probe).cpu()
    saved = restore_checkpoint(path, model, optimizer, scheduler, args, generator, device, verify_exact=True)
    model.eval()
    with torch.inference_mode():
        torch.testing.assert_close(before, model(probe).cpu(), rtol=1e-5, atol=1e-5)
    # Replay an augmented/dropout update from the same RNG+optimizer state.
    def continuation():
        metric, _ = run_pass(model, loader_for(rows[:1], args.data_root, 1, True, generator),
                              device, args, optimizer, max_batches=1, exhaustive=True)
        head = model.head.classify.weight.detach().cpu().clone()
        model.eval()
        with torch.inference_mode():
            output = model(probe).cpu()
        return metric['loss'], head, output
    expected = continuation()
    del saved
    restored = restore_checkpoint(path, model, optimizer, scheduler, args, generator, device, verify_exact=True)
    if restored['epoch'] != 0 or scheduler.step_i != 1:
        raise RuntimeError('Scheduler/epoch roundtrip failed')
    del restored
    actual = continuation()
    replay_diagnostics = compare_replay(expected, actual)
    # Fixed-weight eval batching should not materially change predictions.
    from busbra_inference import predict_batch
    images = next(iter(loader_for(val_rows, args.data_root, len(val_rows))))[0].float().to(device)
    with torch.inference_mode():
        batched = predict_batch(model, images)[0].cpu()
        singles = torch.cat([predict_batch(model, x)[0].cpu() for x in images])
    torch.testing.assert_close(batched, singles, rtol=1e-3, atol=1e-3)
    result = {'passed': True, 'gpu_tested': device.type == 'cuda', 'identity': identity(args),
              'environment': environment(), 'training_checks': checks, 'validation_check': validation,
              'checkpoint_roundtrip': True, 'exact_restored_state': True,
              'controlled_update_replay': True, 'replay_numerical_diagnostics': replay_diagnostics, 'eval_batch_comparison': True,
              'seconds': time.monotonic()-start,
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
              'note': 'Diagnostic updates only; each new training run initializes fresh. Restoration checks model/optimizer/scheduler/RNG exactly; next-update loss/head/logits/probabilities use recorded tolerances. Not a cross-GPU bitwise reproducibility guarantee.'}
    atomic_json(args.run_dir/'smoke_passed.json', result)
    status(args, 'smoke_passed')
    print(json.dumps(result, indent=2), flush=True)


def verify_pilot(args):
    """Official full-data training starts fresh, after a compatible pilot receipt."""
    if args.train_mode != 'full' or args.run_kind != 'training' or args.resume:
        return
    if not args.pilot_report:
        raise ValueError('Full training requires --pilot-report from the separate completed full-data pilot')
    report = read_json(args.pilot_report)
    current = identity(args)
    prior = report.get('identity', {})
    previous_profile = dict(prior.get('profile', {}))
    current_profile = dict(current['profile'])
    if previous_profile.pop('run_kind', None) != 'pilot':
        raise ValueError('Report is not a pilot')
    current_profile.pop('run_kind')
    if (not report.get('passed') or report.get('completed_epochs', 0) < 2 or
        previous_profile != current_profile or
        any(prior.get(k) != current[k] for k in ('source_sha256', 'manifest_sha256', 'selected_csv_sha256'))):
        raise ValueError('Pilot evidence differs from full-run scientific profile/code/data. Run a matching pilot first.')
    if args.pilot_report.parent.resolve() == args.run_dir:
        raise ValueError('Official training needs its own fresh run directory')
    pilot_checkpoint = args.pilot_report.parent/'checkpoints'/report['checkpoint_file']
    if Path(report['checkpoint_file']).name != report['checkpoint_file'] or sha256(pilot_checkpoint) != report['checkpoint_sha256']:
        raise ValueError('Pilot checkpoint missing or changed')


def train(args):
    report = check_smoke(args)
    verify_pilot(args)
    index = load_index(args.run_dir)
    if index['latest'] and not args.resume:
        raise ValueError('Run already has checkpoints. Use --resume or a new run directory.')
    if not args.resume and (args.run_dir/'history.json').exists():
        raise ValueError('Run already has observations. Resume or choose a new directory; refusing silent reset.')
    splits, rows, device, model, optimizer, scheduler, generator = runtime_setup(args)
    if environment() != report['environment']:
        raise ValueError('Environment changed since smoke. Repeat smoke in this runtime.')
    attempt_dir = args.run_dir/'attempts'/args.attempt_id
    attempt_dir.mkdir(parents=True)
    (attempt_dir/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    atomic_json(attempt_dir/'environment.json', environment())
    atomic_json(attempt_dir/'session_controls.json', {
        'save_every': args.save_every, 'keep_last': args.keep_last, 'milestone_every': args.milestone_every,
        'stop_after_epoch': args.stop_after_epoch, 'log_every': args.log_every,
        'check_gradients_every': args.check_gradients_every})
    atomic_json(args.run_dir/'config.json', identity(args))
    start_epoch, best, history = 0, -1.0, []
    if args.resume:
        checkpoint = indexed_path(args.run_dir, 'latest')
        value = restore_checkpoint(checkpoint, model, optimizer, scheduler, args, generator, device)
        start_epoch, best, history = value['epoch']+1, value['best_dice'], value['history']
        del value
        reconcile_history(args.run_dir, history)
    final_epoch = min(args.epochs, args.stop_after_epoch or args.epochs)
    if final_epoch <= start_epoch:
        print(f'Already persisted through epoch {start_epoch}. No updates needed.', flush=True)
        return
    train_loader = loader_for(rows, args.data_root, args.batch_size, True, generator)
    val_loader = loader_for(splits['val'], args.data_root, args.val_batch_size)
    print(f'RUN {args.run_dir}\n{len(rows)} training images / {len(train_loader)} batches; '
          f'{len(splits["val"])} validation images / {len(val_loader)} batches. '
          f'Epochs {start_epoch+1}..{final_epoch}; schedule horizon {args.epochs}.', flush=True)
    interrupted = False
    # SIGINT should stop after an epoch boundary, not serialize a partial epoch.
    import signal
    previous_handler = signal.getsignal(signal.SIGINT)
    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        print('Stop requested: finishing and saving the current epoch. A second hard runtime stop can still lose it.', flush=True)
    signal.signal(signal.SIGINT, request_stop)
    try:
        for epoch in range(start_epoch, final_epoch):
            wall_start = time.monotonic()
            print(f'=== Starting epoch {epoch+1}/{args.epochs} ===', flush=True)
            lr = float(optimizer.param_groups[0]['lr'])
            phase_start = time.monotonic()
            training = train_one_epoch(model, train_loader, device, optimizer, args, epoch+1)
            train_seconds = time.monotonic()-phase_start
            scheduler.step()
            dropblock_step(model)
            phase_start = time.monotonic()
            validation, _ = validate(model, val_loader, device, args, epoch+1)
            val_seconds = time.monotonic()-phase_start
            if training['images'] != len(rows) or validation['images'] != len(splits['val']):
                raise RuntimeError('Epoch did not cover the frozen train/validation selections')
            improved = validation['dice'] > best
            if improved:
                best = validation['dice']
            stopping = interrupted or epoch+1 == final_epoch
            record = {'epoch': epoch+1, 'attempt_id': args.attempt_id, 'lr': lr, 'train': training,
                      'val': validation, 'best_val_dice': best, 'is_best': improved,
                      'train_seconds': train_seconds, 'validation_seconds': val_seconds,
                      'compute_seconds': train_seconds+val_seconds}
            history.append(record)
            # Save observations even when no weights are due. Resume archives any tail.
            atomic_json(args.run_dir/'history.json', history)
            saved_this_epoch = False
            if checkpoint_due(epoch+1, args.save_every, improved, stopping, args.milestone_every):
                status(args, 'saving_checkpoint', epoch+1, last_observed_epoch=epoch+1)
                with tempfile.TemporaryDirectory(prefix='emganet_checkpoint_') as tmp:
                    local = Path(tmp)/'state.pt'
                    start = time.monotonic()
                    torch.save(snapshot(model, optimizer, scheduler, epoch, best, history, args, generator), local)
                    event = publish_checkpoint(local, args, epoch+1, validation['dice'], improved, time.monotonic()-start)
                saved_this_epoch = True
                print(f'Saved {event["file"]}; serialize {event["serialization_seconds"]:.1f}s, '
                      f'copy/verify {event["copy_verify_seconds"]:.1f}s', flush=True)
            status(args, 'epoch_completed', epoch+1, last_observed_epoch=epoch+1,
                   epoch_wall_seconds=time.monotonic()-wall_start)
            print(json.dumps(record), flush=True)
            if stopping or interrupted:
                if not saved_this_epoch:
                    with tempfile.TemporaryDirectory(prefix='emganet_stop_') as tmp:
                        local = Path(tmp)/'state.pt'
                        torch.save(snapshot(model, optimizer, scheduler, epoch, best, history, args, generator), local)
                        publish_checkpoint(local, args, epoch+1, validation['dice'], improved, 0.0)
                break
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    completed = history[-1]['epoch']
    final_phase = 'training_completed' if completed == args.epochs else 'session_stopped'
    status(args, final_phase, completed, last_observed_epoch=completed)
    if args.run_kind == 'pilot' and completed >= 2:
        checkpoint = indexed_path(args.run_dir)
        atomic_json(args.run_dir/'pilot_completed.json', {
            'passed': True, 'completed_epochs': completed, 'training_images': len(rows),
            'validation_images': len(splits['val']), 'identity': identity(args),
            'checkpoint_file': checkpoint.name, 'checkpoint_sha256': sha256(checkpoint),
            'smoke_controlled_update_replay': report['controlled_update_replay']})
    print(f'{final_phase}: epoch {completed}/{args.epochs}. See checkpoint_index.json for latest and best.', flush=True)


def load_inference_model(args):
    """Reconstruct architecture from stored weights; never reset an optimizer."""
    dependencies()
    seed_all(args.seed)
    device = device_for(args)
    path = args.checkpoint or indexed_path(args.run_dir, 'best')
    value = torch.load(path, map_location='cpu', weights_only=True)
    if value.get('format_version') != 2 or value['identity'] != identity(args):
        raise ValueError('Checkpoint does not match this schema/config/code/selection')
    model = model_for(device)
    model.load_state_dict(value['model'], strict=True)
    epoch = value['epoch']+1
    del value
    return model, device, path, epoch


def evaluate(args):
    splits = load_splits(args.data_root, verify_hashes=True)
    check_selection(args, splits)
    model, device, path, epoch = load_inference_model(args)
    metrics, per_image = validate(model, loader_for(splits[args.split], args.data_root, args.val_batch_size), device, args, epoch)
    output = args.run_dir/'evaluation'/f'{args.split}_epoch_{epoch:04d}'
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'per_image_metrics.csv', [{'ID': r['ID'], 'Case': r['Case'], **m}
              for r, m in zip(splits[args.split], per_image)])
    atomic_json(output/'metrics.json', {'checkpoint': str(path), 'checkpoint_sha256': sha256(path),
                'epoch': epoch, 'geometry': '256x256', 'identity': identity(args), 'scores': metrics})
    print(json.dumps(metrics, indent=2), flush=True)


def predict(args):
    """User supplies image paths; ground-truth masks are not required."""
    model, device, path, epoch = load_inference_model(args)
    from busbra_inference import export_predictions
    output = args.output_dir or args.run_dir/'predictions'/f'epoch_{epoch:04d}'
    records = export_predictions(model, args.images, device, output, args.val_batch_size)
    atomic_json(output/'predictions.json', {'checkpoint_sha256': sha256(path), 'identity': identity(args), 'images': records})
    print(f'Predictions exported to {output}', flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'smoke', 'train', 'evaluate', 'predict'])
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--train-mode', choices=['full', 'demo25'], default='full')
    parser.add_argument('--run-kind', choices=['pilot', 'training'], default='training')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--val-batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=0.0003)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--loss', choices=['ce_dice_v1', 'legacy_hybrid'], default='ce_dice_v1')
    parser.add_argument('--epochs', type=int, default=300, help='Total scheduler/training horizon, unchanged across resume')
    parser.add_argument('--stop-after-epoch', type=int, help='Absolute epoch to finish this session; does not change LR horizon')
    parser.add_argument('--save-every', type=int, default=5)
    parser.add_argument('--keep-last', type=int, default=2, help='Compatibility option; automatic deletion is disabled')
    parser.add_argument('--milestone-every', type=int, default=0, help='0 disables permanent milestone retention')
    parser.add_argument('--log-every', type=int, default=20)
    parser.add_argument('--check-gradients-every', type=int, default=100, help='0 disables periodic full-gradient scans; smoke always checks')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--drive-checkpoint-folder-id', help='Drive API folder ID for mounted Drive saves')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--pilot-report', type=Path)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--checkpoint', type=Path, help='Evaluation/prediction checkpoint; otherwise use indexed best')
    parser.add_argument('--images', type=Path, nargs='+', help='Image-only prediction inputs')
    parser.add_argument('--output-dir', type=Path)
    return parser


def validate_arguments(parser, args):
    for name in ('batch_size', 'val_batch_size', 'epochs', 'save_every', 'keep_last', 'log_every'):
        if getattr(args, name) < 1:
            parser.error(name+' must be positive')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('Learning rate must be positive and weight decay nonnegative, both finite')
    if args.check_gradients_every < 0 or args.milestone_every < 0:
        parser.error('Intervals cannot be negative')
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= args.epochs:
        parser.error('Stop epoch must be within the total horizon')
    if args.command == 'train' and args.run_kind == 'pilot' and (args.stop_after_epoch is None or args.stop_after_epoch < 2):
        parser.error('Pilot train requires --stop-after-epoch >= 2; recommended 3')
    if args.command == 'predict' and not args.images:
        parser.error('predict requires --images')
    if args.checkpoint and args.command not in ('evaluate', 'predict'):
        parser.error('--checkpoint is for evaluation/prediction; --resume uses indexed latest')


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_arguments(parser, args)
    args.data_root = args.data_root.expanduser().resolve()
    args.run_dir = ensure_run_dir(args.run_dir.expanduser().resolve())
    args.attempt_id = str(time.time_ns())
    if args.checkpoint:
        args.checkpoint = args.checkpoint.expanduser().resolve()
    try:
        if args.command == 'prepare':
            if load_index(args.run_dir)['latest'] or (args.run_dir/'last.pt').exists():
                raise ValueError('Cannot prepare over a training run; use a new directory or resume directly')
            print(json.dumps(prepare_selection(args.data_root, args.run_dir, args.train_mode, args.seed), indent=2))
        elif args.command == 'smoke':
            smoke(args)
        elif args.command == 'train':
            train(args)
        elif args.command == 'evaluate':
            evaluate(args)
        else:
            predict(args)
    except Exception as error:
        previous = read_json(args.run_dir/'status.json') if (args.run_dir/'status.json').exists() else {}
        atomic_json(args.run_dir/'status.json', {**previous, 'phase': 'failed',
                    'previous_phase': previous.get('phase'), 'error': str(error),
                    'updated_unix': time.time()})
        raise



if __name__ == '__main__':
    main()
