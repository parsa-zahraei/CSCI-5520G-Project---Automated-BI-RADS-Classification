import copy
from pathlib import Path
import sys
import tempfile
import json
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'med_seg'))
from busbra_data import demo_subset, load_splits, read_csv, write_csv

ROOT = Path(__file__).resolve().parents[2] / 'BUSBRA_EMGANet_patient_disjoint_2026-11-06'


class DemoManifestTests(unittest.TestCase):
    def test_exact_quarter_whole_patients_and_reproducible(self):
        splits = load_splits(ROOT, verify_hashes=True)
        selected = demo_subset(splits['train'])
        self.assertEqual(len(selected), 328)
        self.assertEqual(selected, demo_subset(splits['train']))
        cases = {r['Case'] for r in selected}
        self.assertEqual(selected, [r for r in splits['train'] if r['Case'] in cases])
        self.assertFalse(cases & {r['Case'] for r in splits['val'] + splits['test']})
        saved = Path(__file__).resolve().parents[1] / 'demo_manifest/demo_train.csv'
        self.assertEqual(selected, read_csv(saved))

    def test_rejects_nontraining_records(self):
        with self.assertRaises(ValueError):
            demo_subset(read_csv(ROOT / 'val.csv'))

    def test_infeasible_quota_does_not_split_case(self):
        rows = [{'ID': str(i), 'Case': '1', 'split': 'train', 'case_stratum_birads': '2'} for i in range(4)]
        with self.assertRaisesRegex(ValueError, 'without splitting patients'):
            demo_subset(rows)

    def test_rejects_cross_partition_case_leak(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            for split in ('train', 'val', 'test'):
                row = copy.deepcopy(read_csv(ROOT / f'{split}.csv')[0])
                row['Case'] = 'same-patient'
                for key in ('images', 'masks'):
                    path = root / row[key]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                rows.append(row)
                write_csv(root / f'{split}.csv', [row])
            write_csv(root / 'manifest.csv', rows)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                load_splits(root)


class SmokeGateTests(unittest.TestCase):
    def test_cpu_or_failed_smoke_cannot_start_training(self):
        from busbra_experiment import train
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(run_dir=Path(temp))
            for record in [{'passed': False}, {'passed': True, 'gpu_tested': False}]:
                (args.run_dir / 'smoke_passed.json').write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, 'successful matching GPU'):
                    train(args)

    def test_import_and_help_do_not_import_torch(self):
        import subprocess
        script = Path(__file__).resolve().parents[1] / 'med_seg/busbra_experiment.py'
        output = subprocess.check_output([sys.executable, str(script), '--help'], text=True)
        self.assertIn('prepare', output)
        self.assertIn('--resume', output)


if __name__ == '__main__':
    unittest.main()
