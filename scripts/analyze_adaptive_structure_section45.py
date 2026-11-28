#!/usr/bin/env python3
"""Read-only audit of adaptive frontier and coded Gaussian motion support.

Uses all saved baseline frames. Quantized integer motion is classified into
regional-only, mixed and point-only, conditional on nonzero total motion.
No renderer, training, or modifications to historical runs are involved.
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.model.frame_stream_decode import decode_motion
from pipeline.model.frame_stream_format import DecodedState
from scripts.analyze_stop_split_counterfactual import read_symbols, node_depths, cumulative

SCENES = ('coffee_martini', 'cook_spinach', 'cut_roasted_beef',
          'flame_salmon', 'flame_steak', 'sear_steak')
FIELDS = ('scene', 'frame', 'depth', 'regions', 'points',
          'motion_nonzero', 'motion_region_only', 'motion_both', 'motion_point_only',
          'motion_zero', 'motion_cancellation', 'point_motion_residual_nonzero',
          'translation_nonzero', 'translation_region_only', 'translation_both',
          'translation_point_only', 'translation_zero', 'translation_cancellation',
          'translation_ge5', 'translation_ge5_region_only',
          'translation_ge10', 'translation_ge10_region_only')


def classify(share, residual, sl):
    a = np.any(share[:, sl] != 0, axis=1)
    b = np.any(residual[:, sl] != 0, axis=1)
    total = np.any((share[:, sl] + residual[:, sl]) != 0, axis=1)
    only_region = total & a & ~b
    both = total & a & b
    only_point = total & ~a & b
    zero = ~total
    cancelled = zero & a & b
    if not np.array_equal(only_region | both | only_point, total):
        raise ValueError('Quantized motion classification does not partition moving points')
    return dict(nonzero=total, region_only=only_region, both=both,
                point_only=only_point, zero=zero, cancellation=cancelled)


def process_scene(scene, through, writer):
    torch.set_num_threads(2)
    root = ROOT / 'output/baseline' / scene
    stream = root / 'frame_storage/rigid_tree'
    with np.load(stream / 'reference_frame0.npz', allow_pickle=False) as reference:
        state = DecodedState.from_reference(reference)
    if state.frame_index != 0:
        raise ValueError('Expected frame 0 reference')
    parents = state.parents.numpy()
    depths = node_depths(parents)
    start = time.monotonic()
    for frame in range(1, through + 1):
        summary = json.loads((root / 'frame_summary' / f'frame_{frame:03d}.json').read_text())
        manifest = json.loads((stream / f'frame_{frame:03d}.json').read_text())
        packet = (stream / f'motion_{frame:03}.bin').read_bytes()
        _, header, regional, point = read_symbols(packet)
        decoded = decode_motion(packet, state)
        if header[0] != frame or manifest['frame'] != frame or summary['frame'] != frame:
            raise ValueError(f'{scene} frame {frame}: inconsistent frame number')
        if decoded.digest().hex() != manifest['decoded_state_sha256']:
            raise ValueError(f'{scene} frame {frame}: decoded state digest mismatch')
        survivors = decoded.survivor_rows.numpy()
        if len(survivors) != len(decoded.xyz) or not np.array_equal(survivors, np.arange(len(state.xyz))):
            raise ValueError(f'{scene} frame {frame}: births/deletions require separate handling')
        owner = decoded.owner.numpy()
        region_count = np.bincount(owner, minlength=len(parents))
        diagnostics = summary['flat_region_diagnostics']
        recorded = {int(r['node']): int(r['count']) for r in diagnostics['regions']}
        present = np.flatnonzero(region_count)
        if len(recorded) != len(present) or any(recorded.get(int(n)) != int(region_count[n]) for n in present):
            raise ValueError(f'{scene} frame {frame}: region counts disagree with saved diagnostics')
        region_per_point = cumulative(regional, parents, depths)[owner]
        motion = classify(region_per_point, point, slice(None))
        translation = classify(region_per_point, point, slice(0, 3))
        translation_symbols = (region_per_point[:, :3] + point[:, :3]).astype(np.float64)
        translation_magnitude = np.linalg.norm(translation_symbols, axis=1)
        residual_nonzero = np.any(point != 0, axis=1)
        if int(residual_nonzero.sum()) != int(summary['motion_activity']['old_gs_with_local_residual']):
            raise ValueError(f'{scene} frame {frame}: residual count differs from saved diagnostic')
        owner_depth = depths[owner]
        for d in range(1, 6):
            mask = owner_depth == d
            row = dict(scene=scene, frame=frame, depth=d,
                       regions=int(np.count_nonzero(depths[present] == d)), points=int(mask.sum()),
                       point_motion_residual_nonzero=int(np.count_nonzero(mask & residual_nonzero)))
            for prefix, data in (('motion', motion), ('translation', translation)):
                for key, values in data.items():
                    row[prefix + '_' + key] = int(np.count_nonzero(mask & values))
            for threshold in (5, 10):
                strong = translation_magnitude >= threshold
                row[f'translation_ge{threshold}'] = int(np.count_nonzero(mask & strong))
                row[f'translation_ge{threshold}_region_only'] = int(
                    np.count_nonzero(mask & strong & translation['region_only']))
            writer.writerow(row)
        state = decoded
        if frame % 50 == 0 or frame == through:
            print(f'{scene}: {frame}/{through} ({time.monotonic()-start:.1f}s)', file=sys.stderr, flush=True)


def frac(n, d):
    return n / d if d else None


def summarize(path, scenes, through):
    groups = defaultdict(list)
    with path.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            groups[row['scene']].append({k: (v if k == 'scene' else int(v)) for k, v in row.items()})
    result = {}
    numeric = FIELDS[3:]
    for scene in scenes:
        rows = groups[scene]
        if len(rows) != through * 5:
            raise ValueError(f'{scene}: missing depth/frame records')
        levels = {}
        for depth in range(1, 6):
            rs = [r for r in rows if r['depth'] == depth]
            if len(rs) != through or {r['frame'] for r in rs} != set(range(1, through + 1)):
                raise ValueError(f'{scene}: missing frames in depth {depth}')
            levels[str(depth)] = {k: mean(r[k] for r in rs) for k in numeric}
        frames = []
        for frame in range(1, through + 1):
            rs = [r for r in rows if r['frame'] == frame]
            f = {k: sum(r[k] for r in rs) for k in numeric}
            f['coarse_points'] = sum(r['points'] for r in rs if r['depth'] <= 2)
            f['coarse_regions'] = sum(r['regions'] for r in rs if r['depth'] <= 2)
            frames.append(f)
        total = {k: mean(f[k] for f in frames) for k in (*numeric, 'coarse_points', 'coarse_regions')}
        for kind in ('motion', 'translation'):
            total[kind + '_region_only_share_moving_pooled'] = frac(
                sum(f[kind + '_region_only'] for f in frames), sum(f[kind + '_nonzero'] for f in frames))
            total[kind + '_region_only_share_moving_frame_mean'] = mean(
                f[kind + '_region_only'] / f[kind + '_nonzero'] for f in frames if f[kind + '_nonzero'])
        for threshold in (5, 10):
            key = f'translation_ge{threshold}'
            total[key + '_region_only_share_pooled'] = frac(
                sum(f[key + '_region_only'] for f in frames), sum(f[key] for f in frames))
            nonempty = [f[key + '_region_only'] / f[key] for f in frames if f[key]]
            total[key + '_region_only_share_frame_mean'] = mean(nonempty) if nonempty else None
        total['coarse_point_share'] = frac(sum(f['coarse_points'] for f in frames), sum(f['points'] for f in frames))
        total['coarse_region_share'] = frac(sum(f['coarse_regions'] for f in frames), sum(f['regions'] for f in frames))
        coarse_per_frame = np.array([f['coarse_points'] / f['points'] for f in frames])
        total['coarse_point_share_frame_p10_p50_p90'] = np.quantile(coarse_per_frame, [0.1, 0.5, 0.9]).tolist()
        result[scene] = dict(per_depth=levels, total=total)
    keys = list(next(iter(result.values()))['total'].keys())
    aggregate = {k: mean(result[s]['total'][k] for s in scenes)
                 for k in keys if all(isinstance(result[s]['total'][k], (int, float)) for s in scenes)}
    aggregate['per_depth'] = {str(depth): {k: mean(result[s]['per_depth'][str(depth)][k] for s in scenes)
                          for k in numeric} for depth in range(1, 6)}
    return dict(scope='N3DV adaptive baseline; first frame excluded; surviving Gaussians',
                frames_per_scene=through, scenes=list(scenes), per_scene=result,
                scene_equal_average=aggregate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes', nargs='+', choices=SCENES, default=SCENES)
    p.add_argument('--through', type=int, default=299, choices=range(1, 300))
    p.add_argument('--output-prefix', type=Path, required=True)
    args = p.parse_args()
    csv_path = Path(str(args.output_prefix) + '.csv')
    json_path = Path(str(args.output_prefix) + '.json')
    if csv_path.exists() or json_path.exists():
        raise FileExistsError('Choose an unused output prefix')
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for scene in args.scenes:
            process_scene(scene, args.through, writer)
    result = summarize(csv_path, args.scenes, args.through)
    with json_path.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(f'Wrote {csv_path} and {json_path}', flush=True)


if __name__ == '__main__':
    main()
