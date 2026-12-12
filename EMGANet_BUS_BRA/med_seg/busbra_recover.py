"""Explicit migration of the verified historical epoch-2 run into a new directory."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import time
import busbra_experiment as runner
from busbra_data import prepare_selection, sha256
from busbra_run import atomic_json, publish_checkpoint
from busbra_drive import service, metadata, verify_receipt, download

OLD_SOURCE = 'cbbf5355900ea3b94ee6766cf086d8067aef3323a654c5eeec4ea7b38f7d06e1'


def validate_source(value, current):
    if value.get('format_version') != 2 or value.get('epoch') != 1:
        raise ValueError('This migration accepts only the recovered schema-2 epoch-2 checkpoint')
    prior = value['identity']
    if prior.get('source_sha256') != OLD_SOURCE:
        raise ValueError('Unexpected historical source version; refusing implicit migration')
    for key in ('profile', 'manifest_sha256', 'selected_csv_sha256'):
        if prior[key] != current[key]:
            raise ValueError('Recovery scientific identity differs: '+key)
    if [r['epoch'] for r in value['history']] != [1, 2]:
        raise ValueError('Checkpoint history must contain exactly epochs 1 and 2')


def main():
    parser = runner.build_parser()
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--source-file-id', required=True)
    args = parser.parse_args()
    if args.command != 'prepare' or not args.drive_checkpoint_folder_id:
        parser.error('Use prepare with --drive-checkpoint-folder-id')
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        parser.error('Recovery destination must be new and empty')
    if args.run_dir.resolve() == args.source_run.resolve():
        parser.error('Recovery must not overwrite the source run')
    api = service()
    remote = metadata(api, args.source_file_id)
    old_index = json.loads((args.source_run/'checkpoint_index.json').read_text())
    entry = next(r for r in old_index['saved'] if r['epoch'] == 2 and r['file'] == remote['name'])
    verify_receipt(remote, 2477551272, entry['sha256'])
    import torch
    with tempfile.TemporaryDirectory(prefix='emganet_recovery_') as tmp:
        original = download(api, remote['id'], Path(tmp)/'original.pt', entry['sha256'])
        value = torch.load(original, map_location='cpu', weights_only=True)
        prepare_selection(args.data_root, args.run_dir, args.train_mode, args.seed)
        current = runner.identity(args)
        validate_source(value, current)
        archive = args.run_dir/'recovery_archive'
        archive.mkdir()
        for name in ('history.json', 'checkpoint_index.json', 'config.json'):
            source = args.source_run/name
            if source.is_file():
                shutil.copyfile(source, archive/name)
        provenance = {'source_checkpoint': remote, 'source_sha256': entry['sha256'],
            'old_identity': value['identity'], 'new_identity': current,
            'recovered_epoch': 2, 'archived_history_is_observations_only': True}
        # Deliberate storage-code migration; model/optimizer/scheduler/RNG remain untouched.
        value['identity'] = current
        value['recovery_provenance'] = provenance
        migrated = Path(tmp)/'migrated.pt'
        torch.save(value, migrated)
        args.attempt_id = 'recovery_'+str(time.time_ns())
        publish_checkpoint(migrated, args, 2, value['history'][-1]['val']['dice'], True, 0.0)
        atomic_json(args.run_dir/'history.json', value['history'])
        atomic_json(args.run_dir/'recovery_provenance.json', provenance)
        atomic_json(args.run_dir/'config.json', current)
    print('Recovered epoch 2 into', args.run_dir, '; next training epoch is 3. Run smoke, then train --resume.')


if __name__ == '__main__':
    main()
