"""CPU-only control-flow tests plus optional tensor tests (run in Colab too)."""
import ast
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'med_seg'))
from busbra_data import load_splits, prepare_selection, read_csv, select_training_rows, sha256
from busbra_run import (atomic_json, checkpoint_due, checkpoint_name, ensure_run_dir,
                        indexed_path, load_index, publish_checkpoint, reconcile_history)
from busbra_experiment import build_parser, identity, profile, validate_arguments, verify_pilot
DATA = ROOT.parent/'BUSBRA_EMGANet_patient_disjoint_2026-11-06'


class SelectionAndProfileTests(unittest.TestCase):
    def test_full_is_every_frozen_training_row(self):
        rows = load_splits(DATA)['train']
        result = select_training_rows(rows, 'full')
        self.assertEqual(result, rows)
        self.assertEqual(len(result), 1312)
        self.assertEqual(len({r['Case'] for r in result}), 744)

    def test_preparation_is_idempotent_but_refuses_mode_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = prepare_selection(DATA, tmp)
            self.assertEqual(first, prepare_selection(DATA, tmp))
            self.assertEqual(first['fraction_of_training_images'], 1)
            with self.assertRaisesRegex(ValueError, 'different frozen selection'):
                prepare_selection(DATA, tmp, 'demo25')

    def test_stop_and_storage_do_not_change_scientific_profile(self):
        p = build_parser()
        args = p.parse_args(['train', '--data-root', str(DATA), '--run-dir', '/tmp/run'])
        initial = profile(args)
        args.stop_after_epoch = 3
        args.save_every = 1
        args.run_dir = Path('/tmp/other')
        self.assertEqual(profile(args), initial)
        self.assertEqual(initial['epochs'], 300)
        args.loss = 'legacy_hybrid'
        self.assertNotEqual(profile(args), initial)

    def test_stop_validation(self):
        p = build_parser()
        args = p.parse_args(['train', '--data-root', str(DATA), '--run-dir', '/tmp/run',
                             '--run-kind', 'pilot', '--stop-after-epoch', '3'])
        validate_arguments(p, args)
        args.stop_after_epoch = 301
        with mock.patch.object(p, 'error', side_effect=ValueError):
            with self.assertRaises(ValueError):
                validate_arguments(p, args)

    def test_full_training_requires_compatible_separate_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = Path(tmp)/'pilot'; pilot.mkdir()
            full = Path(tmp)/'full'; full.mkdir()
            for folder in (pilot, full):
                prepare_selection(DATA, folder)
            p = build_parser()
            args = p.parse_args(['train', '--data-root', str(DATA), '--run-dir', str(full)])
            args.data_root, args.run_dir = DATA, full
            with self.assertRaisesRegex(ValueError, 'requires --pilot-report'):
                verify_pilot(args)
            pilot_id = identity(args)
            pilot_id['profile']['run_kind'] = 'pilot'
            (pilot/'checkpoints').mkdir()
            checkpoint = pilot/'checkpoints'/'pilot.pt'; checkpoint.write_bytes(b'evidence')
            receipt = {'passed': True, 'completed_epochs': 3, 'identity': pilot_id,
                       'checkpoint_file': checkpoint.name, 'checkpoint_sha256': sha256(checkpoint)}
            args.pilot_report = pilot/'pilot_completed.json'
            atomic_json(args.pilot_report, receipt)
            verify_pilot(args)
            args.weight_decay = 0.001
            with self.assertRaisesRegex(ValueError, 'differs'):
                verify_pilot(args)


class ArtifactTests(unittest.TestCase):
    def test_checkpoint_intervals_best_and_stop(self):
        self.assertFalse(checkpoint_due(2, 5, False, False))
        self.assertTrue(checkpoint_due(2, 5, True, False))
        self.assertTrue(checkpoint_due(3, 5, False, True))
        self.assertTrue(checkpoint_due(5, 5, False, False))
        self.assertTrue(checkpoint_due(25, 10, False, False, 25))

    def test_descriptive_names_and_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = ensure_run_dir(Path(tmp)/'training')
            args = SimpleNamespace(run_dir=run, train_mode='full', run_kind='training', seed=123,
                                   attempt_id='test', keep_last=2, milestone_every=0)
            source = Path(tmp)/'state'; source.write_bytes(b'checkpoint')
            best = None
            for epoch, improved in [(1, True), (5, False), (10, False), (15, False)]:
                meta = publish_checkpoint(source, args, epoch, 0.5, improved, 0.1)
                if improved:
                    best = meta['file']
            index = load_index(run)
            self.assertIn('epoch_0015_valdice_0.500000', index['latest'])
            self.assertEqual(index['best'], best)
            self.assertEqual(len([r for r in index['saved'] if r['available']]), 4)
            self.assertTrue((run/'checkpoints'/index['saved'][1]['file']).exists())
            self.assertTrue(indexed_path(run, 'best').exists())
            indexed_path(run).write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'corrupt'):
                indexed_path(run)

    def test_history_tail_is_archived(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            atomic_json(run/'history.json', [{'epoch': 1}, {'epoch': 2}, {'epoch': 3}])
            reconcile_history(run, [{'epoch': 1}, {'epoch': 2}])
            self.assertEqual(json.loads((run/'history.json').read_text())[-1]['epoch'], 2)
            self.assertEqual(len(list((run/'attempt_history').glob('*.json'))), 1)

    def test_unmounted_drive_is_rejected_before_mkdir(self):
        with mock.patch('busbra_run.os.path.ismount', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'not mounted'):
                ensure_run_dir('/content/drive/MyDrive/should-not-exist')


class SchedulerTests(unittest.TestCase):
    def test_native_scalar_state_and_horizon_resume(self):
        # Extract just the real scheduler to avoid importing plotting/GPU packages.
        tree = ast.parse((ROOT/'med_seg/util/common.py').read_text())
        definition = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CosOneCycle')
        namespace = {'np': SimpleNamespace(cos=math.cos, pi=math.pi)}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), 'scheduler', 'exec'), namespace)
        cls = namespace['CosOneCycle']
        class Optimizer:
            def __init__(self): self.param_groups = [{'lr': 0.003}]
            def state_dict(self): return {'param_groups': self.param_groups}
        opt = Optimizer(); scheduler = cls(opt, 0.003, 300, up_rate=0)
        for _ in range(3): scheduler.step()
        state = scheduler.state_dict()
        self.assertEqual(state['step_i'], 3)
        self.assertIs(type(state['new_lr']), float)
        other_opt = Optimizer(); other = cls(other_opt, 0.003, 300, up_rate=0)
        other.load_state_dict(state)
        scheduler.step(); other.step()
        self.assertEqual(opt.param_groups[0]['lr'], other_opt.param_groups[0]['lr'])
        wrong = cls(Optimizer(), 0.003, 3, up_rate=0)
        with self.assertRaisesRegex(ValueError, 'epochs'):
            wrong.load_state_dict(state)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'), 'requires torch/numpy; run in Colab')
class TensorTests(unittest.TestCase):
    def test_corrected_loss_manual_formula_and_spatial_symmetry(self):
        import torch
        from busbra_objectives import ce_dice_v1
        logits = torch.tensor([[[[1., 2., -1.], [2., 1., 0.]], [[-1., 0., 2.], [0., 2., 1.]]]], requires_grad=True)
        target = torch.tensor([[[0, 0, 1], [0, 1, 1]]])
        p = logits.softmax(1)[:, 1]
        expected = torch.nn.functional.cross_entropy(logits, target)+1-(2*(p*target).sum()+1e-6)/(p.sum()+target.sum()+1e-6)
        loss = ce_dice_v1(logits, target)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(loss, ce_dice_v1(logits.transpose(2, 3), target.transpose(1, 2)))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0)

    def test_background_errors_and_image_only_batches(self):
        import torch
        from busbra_objectives import ce_dice_v1
        from busbra_inference import predict_batch
        target = torch.zeros((1, 2, 3), dtype=torch.long)
        correct = torch.stack([torch.full((1, 2, 3), 10.), torch.full((1, 2, 3), -10.)], 1)
        self.assertLess(float(ce_dice_v1(correct, target)), float(ce_dice_v1(-correct, target)))
        class Model(torch.nn.Module):
            def forward(self, images): return torch.stack([images[:, 0], -images[:, 0]], 1)
        model = Model()
        _, probabilities, masks = predict_batch(model, torch.ones(3, 256, 256))
        self.assertEqual(tuple(masks.shape), (1, 256, 256))
        self.assertFalse(model.training)
        self.assertFalse(probabilities.requires_grad)
        self.assertTrue((masks == 0).all())


    def test_train_stop_then_resume_restores_history_and_scheduler(self):
        """Real CPU tensors/optimizer with a tiny replacement network, not EMGANet."""
        import torch
        import numpy as np
        import types
        import busbra_experiment as experiment
        tree = ast.parse((ROOT/'med_seg/util/common.py').read_text())
        definition = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CosOneCycle')
        namespace = {'np': np}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), 'scheduler', 'exec'), namespace)
        scheduler_class = namespace['CosOneCycle']
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 2, 1)
                self.neck = torch.nn.Module()
            def forward(self, images): return self.conv(images)
        def setup(args):
            torch.manual_seed(123); np.random.seed(123)
            model = Model()
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            scheduler = scheduler_class(optimizer, args.learning_rate, args.epochs, up_rate=0)
            return {'val': [{}, {}]}, [{}, {}], torch.device('cpu'), model, optimizer, scheduler, torch.Generator().manual_seed(123)
        def loader(*args, **kwargs):
            return [(torch.ones(2, 3, 256, 256), torch.ones(2, 256, 256, dtype=torch.long))]
        from busbra_objectives import objective
        drop_module = types.ModuleType('models.block.Drop')
        drop_module.DropBlock = torch.nn.Identity
        with tempfile.TemporaryDirectory() as tmp:
            run = ensure_run_dir(Path(tmp)/'run')
            prepare_selection(DATA, run)
            parser = build_parser()
            args = parser.parse_args(['train', '--data-root', str(DATA), '--run-dir', str(run),
                                      '--train-mode', 'demo25', '--epochs', '3', '--stop-after-epoch', '1'])
            args.run_dir, args.data_root, args.attempt_id = run, DATA, 'first'
            env = {'synthetic_test': True}
            with mock.patch.multiple(experiment, torch=torch, np=np, objective=objective, create=True), \
                 mock.patch.object(experiment, 'runtime_setup', side_effect=setup), \
                 mock.patch.object(experiment, 'loader_for', side_effect=loader), \
                 mock.patch.object(experiment, 'check_smoke', return_value={'environment': env}), \
                 mock.patch.object(experiment, 'environment', return_value=env), \
                 mock.patch.object(experiment, 'dropblock_step', create=True), \
                 mock.patch.object(experiment.subprocess, 'check_output', return_value='test'), \
                 mock.patch.dict(sys.modules, {'models.block.Drop': drop_module}):
                experiment.train(args)
                first = torch.load(indexed_path(run), map_location='cpu', weights_only=True)
                self.assertEqual(first['epoch'], 0)
                self.assertEqual(first['scheduler']['step_i'], 1)
                args.resume, args.stop_after_epoch, args.attempt_id = True, None, 'second'
                experiment.train(args)
                last = torch.load(indexed_path(run), map_location='cpu', weights_only=True)
                self.assertEqual(last['epoch'], 2)
                self.assertEqual(last['scheduler']['step_i'], 3)
                self.assertEqual([r['epoch'] for r in last['history']], [1, 2, 3])
                self.assertEqual(last['history'][0], first['history'][0])
                self.assertEqual(last['history'][1]['lr'], first['optimizer']['param_groups'][0]['lr'])


    def test_replay_bounds_and_exact_restore_checks(self):
        import torch
        import busbra_experiment as experiment
        with mock.patch.object(experiment, 'torch', torch, create=True):
            expected = (1.0, torch.ones(2, 2), torch.zeros(1, 2, 8, 8))
            small = expected[2].clone(); small[:, 1] += 0.00025
            diagnostic = experiment.compare_replay(expected, (1.0, expected[1].clone(), small))
            self.assertLess(diagnostic['foreground_probability_max_absolute_difference'], 0.0001)
            large = expected[2].clone(); large[:, 1] += 0.01
            with self.assertRaises(AssertionError):
                experiment.compare_replay(expected, (1.0, expected[1], large))
            experiment.assert_state_equal({'x': torch.tensor([1.])}, {'x': torch.tensor([1.])})
            with self.assertRaises(AssertionError):
                experiment.assert_state_equal({'x': torch.tensor([1.0001])}, {'x': torch.tensor([1.])})


if __name__ == '__main__':
    unittest.main()
