import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'med_seg'))
from busbra_drive import verify_receipt
from busbra_run import publish_checkpoint, load_index, ensure_run_dir
from busbra_recover import validate_source, OLD_SOURCE

class SafetyTests(unittest.TestCase):
    def test_receipt_rejects_missing_checksum_size_or_trash(self):
        good = {'size': '3', 'sha256Checksum': 'abc', 'trashed': False}
        verify_receipt(good, 3, 'abc')
        for bad in ({**good, 'size':'2'}, {**good, 'trashed':True}, {**good, 'sha256Checksum':None}):
            with self.assertRaises(IOError): verify_receipt(bad, 3, 'abc')

    def test_failed_remote_save_preserves_index_and_previous_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = ensure_run_dir(Path(tmp)/'run')
            source = Path(tmp)/'state'; source.write_bytes(b'abc')
            args = SimpleNamespace(run_dir=run,train_mode='full',run_kind='training',seed=123,
                attempt_id='a',milestone_every=0,keep_last=2,drive_checkpoint_folder_id=None)
            first = publish_checkpoint(source,args,1,.5,True,0)
            original = (run/'checkpoint_index.json').read_bytes()
            args.drive_checkpoint_folder_id='remote'
            with patch('busbra_drive.upload', side_effect=IOError('not confirmed')):
                with self.assertRaises(IOError): publish_checkpoint(source,args,2,.6,True,0)
            self.assertEqual(original,(run/'checkpoint_index.json').read_bytes())
            self.assertTrue((run/'checkpoints'/first['file']).exists())

    def test_explicit_migration_rejects_scientific_changes_and_wrong_epoch(self):
        current = {'profile': {'learning_rate':.0003},'manifest_sha256':'m','selected_csv_sha256':'s'}
        value = {'format_version':2,'epoch':1,'history':[{'epoch':1},{'epoch':2}],
                 'identity':{**current,'source_sha256':OLD_SOURCE}}
        validate_source(value,current)
        with self.assertRaises(ValueError): validate_source(value,{**current,'profile':{'learning_rate':.003}})
        with self.assertRaises(ValueError): validate_source({**value,'epoch':22},current)

    def test_remote_save_commits_receipt_and_journal_without_pruning(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = ensure_run_dir(Path(tmp)/'run')
            source = Path(tmp)/'state'; source.write_bytes(b'abc')
            args = SimpleNamespace(run_dir=run,train_mode='full',run_kind='training',seed=123,
                attempt_id='a',milestone_every=0,keep_last=2,drive_checkpoint_folder_id='remote')
            def confirmed(path, folder):
                from busbra_data import sha256
                return {'id':Path(path).name,'size':str(Path(path).stat().st_size),
                        'sha256Checksum':sha256(path),'trashed':False}
            with patch('busbra_drive.upload', side_effect=confirmed) as upload:
                record = publish_checkpoint(source,args,2,.7,True,0)
            self.assertEqual(upload.call_count,2)
            self.assertEqual(load_index(run)['latest'],record['file'])
            self.assertTrue(record['drive_receipt']['id'].endswith('.pt'))
            self.assertTrue((run/'last_index_receipt.json').exists())
