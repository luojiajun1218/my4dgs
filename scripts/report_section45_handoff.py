#!/usr/bin/env python3
"""Summarize existing N3DV packet audits and saved region diagnostics for Sec. 4.5.

Run from the repository root. This is read-only and does not train or decode.
Each scene's 299 dynamic frames and each scene contribute equally.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

SCENES = ('coffee_martini', 'cook_spinach', 'cut_roasted_beef',
          'flame_salmon', 'flame_steak', 'sear_steak')
HIERARCHY = Path('output/depth0-5/metadata/n3dv_hierarchy_1_5_20261116_metadata/all_scenes_summary.json')
STORAGE = Path('output/storage zero/metadata/n3dv_storage_zero_20261117_metadata/all_scenes_summary.json')
COMPONENTS = ('motion', 'full_attribute_update', 'opacity_update',
              'regional_full_attributes', 'manifest')


def audit_rows(path, modes):
    data = json.loads(path.read_text())['scenes']
    assert set(data) == set(SCENES)
    result = {}
    for mode in modes:
        rows = [data[scene][mode] for scene in SCENES]
        for row in rows:
            assert abs(sum(row['component_kb'].values()) - row['dynamic_kb']) < 1e-6
        result[mode] = {
            'psnr': mean(r['psnr'] for r in rows),
            'storage': mean(r['dynamic_kb'] for r in rows),
            'regions': mean(r['active_regions'] for r in rows),
            **{key: mean(r['component_kb'][key] for r in rows) for key in COMPONENTS},
        }
    return result


def region_stats(root, mode):
    per_scene = {}
    for scene in SCENES:
        base = root / scene
        if mode == 'zero':
            candidates = sorted(base.glob('*/frame_summary'))
            if len(candidates) != 1:
                raise ValueError(f'Expected one run for {scene}, got {candidates}')
            summary_dir = candidates[0]
        else:
            summary_dir = base / 'frame_summary'
        paths = [summary_dir / f'frame_{i:03}.json' for i in range(1, 300)]
        totals = defaultdict(float)
        for i, path in enumerate(paths, 1):
            d = json.loads(path.read_text())
            assert d['frame'] == i
            diag = d['flat_region_diagnostics']
            regions = diag['regions']
            assert len(regions) == diag['active_regions']
            counts = defaultdict(int)
            for region in regions:
                depth = int(region['depth'])
                counts[depth] += 1
                totals[f'regions_{depth}'] += 1
                totals[f'points_{depth}'] += region['count']
                totals[f'residual_{depth}'] += region['local_residual_count']
            assert all(counts[int(k)] == v for k, v in diag['active_regions_by_depth'].items())
        per_scene[scene] = {k: v / 299 for k, v in totals.items()}
    return {key: mean(per_scene[s].get(key, 0) for s in SCENES)
            for key in set().union(*(v.keys() for v in per_scene.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regions', action='store_true', help='also read saved per-frame region diagnostics')
    args = parser.parse_args()
    tables = {'hierarchy': audit_rows(HIERARCHY, ('baseline', 'depth1', 'depth2', 'depth3', 'depth4', 'depth5')),
              'storage_ablation': audit_rows(STORAGE, ('baseline', 'zero'))}
    if args.regions:
        tables['region_diagnostics'] = {
            'baseline': region_stats(Path('output/baseline'), 'baseline'),
            'zero': region_stats(Path('output/storage zero'), 'zero'),
        }
    print(json.dumps(tables, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
