"""Manifest validation and deterministic patient-grouped demo sampling (stdlib)."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot write an empty manifest')
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_splits(root, verify_hashes=False):
    root = Path(root).resolve()
    master = read_csv(root / 'manifest.csv')
    splits = {}
    all_cases = set()
    ids = set()
    for split in ('train', 'val', 'test'):
        rows = read_csv(root / f'{split}.csv')
        if not rows or rows != [r for r in master if r['split'] == split]:
            raise ValueError(f'{split}: empty or inconsistent with manifest.csv')
        cases = {r['Case'] for r in rows}
        if cases & all_cases:
            raise ValueError('Cases overlap between partitions')
        all_cases |= cases
        for row in rows:
            if row['ID'] in ids:
                raise ValueError('Duplicate image ID')
            ids.add(row['ID'])
            for key, digest in (('images', 'image_sha256'), ('masks', 'mask_sha256')):
                path = (root / row[key]).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise ValueError(f'Missing or unsafe path: {row[key]}')
                if path.stem != row['ID']:
                    raise ValueError(f'Pairing mismatch: {path}')
                if verify_hashes and sha256(path) != row[digest]:
                    raise ValueError(f'Hash mismatch: {path}')
        splits[split] = rows
    if len(ids) != len(master):
        raise ValueError('Manifest has unrecognized splits or duplicate records')
    return splits


def demo_subset(rows, fraction=0.25, seed=123):
    """Exact image quota with whole cases, stratified by recorded case BI-RADS.

    Largest-remainder image budgets per stratum; hash-ordered subset-sum selects
    complete cases. Fail rather than splitting a case if a quota is infeasible.
    """
    if not 0 < fraction <= 1 or any(r['split'] != 'train' for r in rows):
        raise ValueError('Demo selection requires train-only rows and 0 < fraction <= 1')
    groups = defaultdict(list)
    for row in rows:
        groups[row['Case']].append(row)
    strata = defaultdict(list)
    for case, views in groups.items():
        labels = {v['case_stratum_birads'] for v in views}
        if len(labels) != 1:
            raise ValueError('Inconsistent case stratification label')
        strata[next(iter(labels))].append(case)
    keys = sorted(strata, key=int)
    exact = {s: sum(len(groups[c]) for c in strata[s]) * fraction for s in keys}
    quotas = {s: math.floor(exact[s]) for s in keys}
    target = math.floor(len(rows) * fraction + 0.5)
    for s in sorted(keys, key=lambda s: (-(exact[s] - quotas[s]), int(s)))[:target-sum(quotas.values())]:
        quotas[s] += 1
    selected = set()
    for s in keys:
        ordered = sorted(strata[s], key=lambda c: (hashlib.sha256(f'demo:{seed}:{c}'.encode()).hexdigest(), int(c)))
        possible = {0: ()}
        for case in ordered:
            for total, chosen in list(possible.items()):
                new = total + len(groups[case])
                if new <= quotas[s] and new not in possible:
                    possible[new] = chosen + (case,)
            if quotas[s] in possible:
                break
        if quotas[s] not in possible:
            raise ValueError(f'Cannot meet image quota {quotas[s]} in stratum {s} without splitting patients')
        selected.update(possible[quotas[s]])
    result = [r for r in rows if r['Case'] in selected]
    assert len(result) == target
    return result


def prepare(root, output, seed=123):
    splits = load_splits(root, verify_hashes=True)
    rows = demo_subset(splits['train'], seed=seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'demo_train.csv', rows)
    summary = {
        'fraction_of_training_images': len(rows) / len(splits['train']),
        'images': len(rows), 'cases': len({r['Case'] for r in rows}),
        'seed': seed, 'manifest_sha256': sha256(Path(root) / 'manifest.csv'),
        'demo_csv_sha256': sha256(output / 'demo_train.csv'),
        'algorithm': 'largest remainder image quotas per case BI-RADS; SHA256 demo:<seed>:<Case>; whole-case subset sum',
        'strata_images': {s: sum(r['case_stratum_birads'] == s for r in rows) for s in sorted({r['case_stratum_birads'] for r in rows})},
        'test_used_for_training_or_selection': False,
    }
    (output / 'demo_subset.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def select_training_rows(rows, mode='full', seed=123):
    """Select existing train members; full mode never resplits or samples cases."""
    if not rows or any(row['split'] != 'train' for row in rows):
        raise ValueError('Selection requires nonempty training-only rows')
    if mode == 'full':
        return list(rows)
    if mode == 'demo25':
        return demo_subset(rows, seed=seed)
    raise ValueError(f'Unknown training mode: {mode}')


def prepare_selection(root, output, mode='full', seed=123):
    """Validate the frozen dataset and persist a schema-2 selection once.

    Legacy prepare()/demo_train.csv remain for historical subset reproducibility.
    Repeated preparation is allowed only for identical selection artifacts.
    """
    splits = load_splits(root, verify_hashes=True)
    rows = select_training_rows(splits['train'], mode, seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'selected_train.csv'
    if target.exists() and read_csv(target) != rows:
        raise ValueError('Run has a different frozen selection; use a new run directory')
    if not target.exists():
        write_csv(target, rows)
    summary = {
        'schema_version': 2, 'mode': mode, 'seed': seed,
        'images': len(rows), 'cases': len({r['Case'] for r in rows}),
        'fraction_of_training_images': len(rows)/len(splits['train']),
        'manifest_sha256': sha256(Path(root)/'manifest.csv'),
        'selected_csv_sha256': sha256(target),
        'algorithm': 'all frozen training rows in manifest order' if mode == 'full' else 'legacy deterministic whole-case demo25 selection',
        'validation_images': len(splits['val']), 'test_images': len(splits['test']),
        'test_used_for_training_or_selection': False,
    }
    (output/'selection.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary
