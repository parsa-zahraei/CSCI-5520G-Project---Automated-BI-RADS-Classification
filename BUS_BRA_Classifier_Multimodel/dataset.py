"""Frozen original-resolution BUS-BRA data. No PyTorch import needed to prepare."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image

CLASS_MAP = {'2': 0, '3': 1, '4': 2, '5': 3}
EXPECTED = {'train': (1312, 744), 'val': (286, 161), 'test': (277, 159)}
PROFILE = 'busbra_matlab_order_v1_bicubic_logical_approx'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Missing or unsafe dataset path: {relative}')
    return path


def validate(root, hashes=False):
    root = Path(root)
    rows = read_rows(root/'manifest.csv')
    seen, all_cases, splits = set(), set(), {}
    for split, (n, cases_n) in EXPECTED.items():
        group = [r for r in rows if r['split'] == split]
        if group != read_rows(root/f'{split}.csv'):
            raise ValueError('Split table differs from manifest: '+split)
        cases = {r['Case'] for r in group}
        if len(group) != n or len(cases) != cases_n or cases & all_cases:
            raise ValueError('Frozen split membership/count violation: '+split)
        all_cases |= cases
        for row in group:
            if row['ID'] in seen or row['BIRADS'] not in CLASS_MAP:
                raise ValueError('Invalid ID or BI-RADS target')
            seen.add(row['ID'])
            if row.get('class_index', str(CLASS_MAP[row['BIRADS']])) != str(CLASS_MAP[row['BIRADS']]):
                raise ValueError('Invalid class mapping')
            for field, hash_field in [('images','image_sha256'), ('masks','mask_sha256')]:
                path = safe_path(root,row[field])
                if path.stem != row['ID']:
                    raise ValueError('Image/mask ID pairing differs')
                if hashes and digest(path) != row[hash_field]:
                    raise ValueError('Checksum differs: '+str(path))
        splits[split] = group
    if len(seen) != len(rows):
        raise ValueError('Unknown split or duplicate rows')
    return splits


def prepare(project, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Dataset destination already exists; refusing overwrite. Use validate instead.')
    frozen = project/'BUSBRA_EMGANet_patient_disjoint_2026-11-06'
    source_rows = read_rows(frozen/'manifest.csv')
    # Validate all sources before creating any output.
    for row in source_rows:
        for key in ('image','mask'):
            p = safe_path(project, row['source_'+key])
            if digest(p) != row['source_'+key+'_sha256']:
                raise ValueError('Original source checksum changed: '+str(p))
        with Image.open(project/row['source_image']) as im, Image.open(project/row['source_mask']) as mask:
            if im.size != mask.size or im.mode != 'L' or mask.mode != '1' or mask.getbbox() is None:
                raise ValueError('Unexpected original geometry/encoding: '+row['ID'])
    output.mkdir(parents=True)
    result = []
    for row in source_rows:
        item = dict(row)
        for key, folder in [('image','images'), ('mask','masks')]:
            source = project/row['source_'+key]
            relative = f"{row['split']}/{folder}/{row['ID']}.png"
            target = output/relative; target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
            item[folder] = relative
            item[key+'_sha256'] = row['source_'+key+'_sha256']
            if digest(target) != item[key+'_sha256']:
                raise IOError('Copied file checksum mismatch')
        with Image.open(output/item['images']) as im:
            item['actual_source_width'],item['actual_source_height'] = map(str,im.size)
        # These new files are originals; remove inherited prepared-256 claims.
        item.pop('prepared_width',None); item.pop('prepared_height',None)
        item['class_index'] = str(CLASS_MAP[item['BIRADS']])
        result.append(item)
    write_rows(output/'manifest.csv',result)
    for split in EXPECTED:
        write_rows(output/f'{split}.csv',[r for r in result if r['split']==split])
    shutil.copyfile(frozen/'case_assignments.csv',output/'case_assignments.csv')
    shutil.copyfile(project/'BUSBRA'/'LICENSE.txt',output/'LICENSE.txt')
    provenance = {'schema':1,'original_manifest_sha256':digest(frozen/'manifest.csv'),
        'manifest_sha256':digest(output/'manifest.csv'),'class_map':CLASS_MAP,
        'profile':PROFILE,'source_files_byte_identical':True,'new_patient_split':False}
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    (output/'README.md').write_text('# BUS-BRA-Classifier\n\nOriginal-resolution grayscale images and 1-bit GT masks, copied byte-for-byte.\n'
        'Frozen patient-disjoint membership and per-view BI-RADS labels retained.\n'
        'Train: 1312 images/744 cases; val: 286/161; test: 277/159.\n'
        'Images/masks are NOT resized. Deterministic processing is performed by BUSBRA_Classification/transforms.py.\n'
        'Source BBOX/Width/Height are metadata; use actual pixels for ROI bounds. Case 856 retains labels 4 and 5.\n'
        'See provenance.json and the classifier README for verification and usage.\n'
        'Original dataset license is preserved in LICENSE.txt. Cite Gomez-Flores, Gregorio-Calas and Pereira, Medical Physics 51 (2024), 3110-3123, DOI 10.1002/mp.16812.\n')
    validate(output, hashes=True)
    print(json.dumps(provenance,indent=2))


class ClassificationData:
    """Map-style Dataset; PyTorch DataLoader needs len/getitem, not inheritance."""
    def __init__(self, root, rows, mode='image', training=False, seed=123):
        self.root, self.rows, self.mode = Path(root), list(rows), mode
        self.training,self.seed,self.epoch = training,seed,0
        self.cache = {}  # At most about 126 MiB for full-training ROI gray+boolean inputs.

    def __len__(self): return len(self.rows)

    def __getitem__(self, index):
        import numpy as np
        import torch
        from transforms import preprocess, augment, normalize
        row = self.rows[index]
        mask = safe_path(self.root,row['masks']) if self.mode=='roi' else None
        if index not in self.cache:
            gray, binary, _ = preprocess(safe_path(self.root,row['images']),mask,self.mode)
            self.cache[index] = (gray, binary)
        gray, binary = self.cache[index]
        if self.training:
            import random
            key=f"{self.seed}:{self.epoch}:{row['ID']}".encode()
            rng=random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8],'big'))
            gray,binary,_ = augment(gray,binary,rng)
        x=normalize(gray,binary,self.mode)
        return {'image':torch.from_numpy(np.ascontiguousarray(x)),
                'target':CLASS_MAP[row['BIRADS']],'ID':row['ID'],'Case':row['Case']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','validate'])
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--data-root',type=Path,required=True)
    a=p.parse_args()
    if a.command=='prepare': prepare(a.project_root,a.data_root)
    else:
        print({k:len(v) for k,v in validate(a.data_root,True).items()})
