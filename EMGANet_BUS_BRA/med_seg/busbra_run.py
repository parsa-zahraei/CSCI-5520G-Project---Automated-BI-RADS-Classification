"""Run artifacts and checkpoint indexing; no PyTorch dependency."""
import json
import os
from pathlib import Path
import shutil
import time

from busbra_data import sha256


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def ensure_run_dir(path):
    """Never create a local look-alike of an unmounted standard Colab Drive."""
    path = Path(path).resolve()
    mount = Path('/content/drive')
    if path.is_relative_to(mount):
        if not os.path.ismount(mount) or not (mount/'MyDrive').is_dir():
            raise RuntimeError('Google Drive is not mounted at /content/drive. Run drive.mount first.')
    path.mkdir(parents=True, exist_ok=True)
    (path/'checkpoints').mkdir(exist_ok=True)
    return path


def checkpoint_name(mode, kind, seed, epoch, dice):
    if mode not in ('full', 'demo25') or kind not in ('pilot', 'training'):
        raise ValueError('Invalid checkpoint classification')
    return f'emganet_busbra_{mode}_{kind}_seed{seed}_epoch_{epoch:04d}_valdice_{dice:.6f}.pt'


def checkpoint_due(epoch, interval, improved, stopping, milestone=0):
    return improved or stopping or epoch % interval == 0 or bool(milestone and epoch % milestone == 0)


def empty_index():
    return {'schema_version': 2, 'latest': None, 'best': None, 'saved': []}


def load_index(run_dir):
    path = Path(run_dir)/'checkpoint_index.json'
    return read_json(path) if path.exists() else empty_index()


def indexed_path(run_dir, which='latest', verify=True):
    index = load_index(run_dir)
    name = index.get(which)
    if not name:
        raise ValueError(f'No {which} checkpoint recorded; consult checkpoint_index.json')
    path = Path(run_dir)/'checkpoints'/name
    if Path(name).name != name:
        raise ValueError('Unsafe checkpoint index path')
    record = next(r for r in index['saved'] if r['file'] == name and r['available'])
    if record.get('drive_receipt'):
        from busbra_drive import service, metadata, verify_receipt, download
        api = service()
        remote = metadata(api, record['drive_receipt']['id'])
        verify_receipt(remote, record['bytes'], record['sha256'])
        cache = Path('/tmp/emganet_verified_checkpoints')
        cache.mkdir(exist_ok=True)
        path = cache/name
        if not path.is_file() or sha256(path) != record['sha256']:
            download(api, remote['id'], path, record['sha256'])
    if not path.is_file() or (verify and sha256(path) != record['sha256']):
        raise ValueError(f'Checkpoint missing or corrupt: {path}. A retained fallback is listed in the index.')
    return path


def publish_checkpoint(local_file, args, epoch, dice, improved, serialization_seconds):
    """Publish one snapshot after transport verification; never prune files.

    """
    start = time.monotonic()
    index = load_index(args.run_dir)
    name = checkpoint_name(args.train_mode, args.run_kind, args.seed, epoch, dice)
    name = name[:-3]+f'_attempt_{args.attempt_id}.pt'
    path = args.run_dir/'checkpoints'/name
    if path.exists() or any(r['file'] == name for r in index['saved']):
        raise ValueError(f'Checkpoint already exists in this attempt: {name}')
    local_digest = sha256(local_file)
    receipt = None
    folder_id = getattr(args, 'drive_checkpoint_folder_id', None)
    if str(args.run_dir).startswith('/content/drive/') and not folder_id:
        raise RuntimeError('Mounted Drive checkpoints require --drive-checkpoint-folder-id')
    if folder_id:
        from busbra_drive import upload
        with __import__('tempfile').TemporaryDirectory() as stage:
            named = Path(stage)/name
            os.link(local_file, named)
            receipt = upload(named, folder_id)
    else:
        tmp = path.with_suffix('.pt.tmp')
        shutil.copyfile(local_file, tmp)
        if sha256(tmp) != local_digest:
            raise IOError('Transferred checkpoint hash differs')
        os.replace(tmp, path)
    record = {'file': name, 'epoch': epoch, 'val_dice': dice, 'sha256': local_digest,
              'available': True, 'milestone': bool(args.milestone_every and epoch % args.milestone_every == 0),
              'drive_receipt': receipt, 'bytes': Path(local_file).stat().st_size, 'serialization_seconds': serialization_seconds,
              'copy_verify_seconds': time.monotonic()-start}
    index['saved'].append(record)
    index['latest'] = name
    if improved:
        index['best'] = name
    if folder_id:
        # Immutable remote journal survives loss/delay of the mounted metadata view.
        with __import__('tempfile').TemporaryDirectory() as journal:
            journal_path = Path(journal)/f'checkpoint_index_epoch_{epoch:04d}_{args.attempt_id}.json'
            atomic_json(journal_path, index)
            journal_receipt = upload(journal_path, folder_id)
        atomic_json(args.run_dir/'last_index_receipt.json', journal_receipt)
    atomic_json(args.run_dir/'checkpoint_index.json', index)
    # Retention is manual: never remove previous recovery points.
    return record


def reconcile_history(run_dir, checkpoint_history):
    """Archive observations newer than recovery state before replaying epochs."""
    path = Path(run_dir)/'history.json'
    if path.exists() and read_json(path) != checkpoint_history:
        archive = Path(run_dir)/'attempt_history'
        archive.mkdir(exist_ok=True)
        shutil.copyfile(path, archive/f'history_before_resume_{time.time_ns()}.json')
    atomic_json(path, checkpoint_history)
