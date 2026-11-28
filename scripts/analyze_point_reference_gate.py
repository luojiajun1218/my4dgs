#!/usr/bin/env python3
"""Read-only analysis of adaptive gates against point-only motion as a reference.

Compare eligible reachable Stop/Split candidate nodes at the same depth.
No training, renderer, or modifications to historical outputs are performed.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.model.frame_stream_decode import decode_motion
from pipeline.model.frame_stream_format import DecodedState

SCENES = ('coffee_martini', 'cook_spinach', 'cut_roasted_beef',
          'flame_salmon', 'flame_steak', 'sear_steak')
EDGES = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
COLUMNS = ('scene', 'frame', 'depth', 'node', 'decision', 'points', 'mean_motion_norm',
           'motion_std_norm', 'heterogeneity_ratio', 'nonzero_translation_fraction',
           'position_disagreement_norm', 'adaptive_motion_std_norm', 'adaptive_mean_motion_norm')


def process_scene(scene, max_frame, writer):
    torch.set_num_threads(2)
    run = ROOT / 'output/baseline' / scene
    stream = run / 'frame_storage/rigid_tree'
    config = OmegaConf.load(run / 'config.yaml')
    # Validate against the actual stream step in every frame.
    setting = OmegaConf.to_container(config, resolve=True)
    def find_key(obj, key):
        found = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == key:
                    found.append(float(v))
                found.extend(find_key(v, key))
        elif isinstance(obj, list):
            for v in obj:
                found.extend(find_key(v, key))
        return found
    steps = find_key(setting, 'motion_xyz_step_extent')
    if len(set(steps)) != 1:
        raise ValueError(f'{scene}: ambiguous quantization setting {steps}')
    rel_step = steps[0]
    with np.load(stream / 'reference_frame0.npz', allow_pickle=False) as reference:
        state = DecodedState.from_reference(reference)
    candidates = [p for p in (ROOT / 'output/depth0-5' / scene / 'depth0').iterdir()
                  if (p / 'frame_storage/rigid_tree/reference_frame0.npz').is_file()]
    if len(candidates) != 1:
        raise ValueError(f'{scene}: expected a single point-only run')
    point_stream = candidates[0] / 'frame_storage/rigid_tree'
    ref_a, ref_b = stream / 'reference_frame0.npz', point_stream / 'reference_frame0.npz'
    sha = lambda p: hashlib.sha256(p.read_bytes()).digest()
    if sha(ref_a) != sha(ref_b):
        raise ValueError(f'{scene}: reference frame differs')
    with np.load(ref_b, allow_pickle=False) as reference:
        point_state = DecodedState.from_reference(reference)
    if state.frame_index != 0:
        raise ValueError('Expected frame-zero reference')
    start = time.monotonic()
    for frame in range(1, max_frame + 1):
        summary = json.loads((run / 'frame_summary' / f'frame_{frame:03d}.json').read_text())
        manifest = json.loads((stream / f'frame_{frame:03d}.json').read_text())
        if summary['frame'] != frame or manifest['frame'] != frame:
            raise ValueError(f'{scene}: incorrect frame identity')
        decoded = decode_motion((stream / f'motion_{frame:03d}.bin').read_bytes(), state)
        if decoded.digest().hex() != manifest['decoded_state_sha256']:
            raise ValueError(f'{scene} frame {frame}: decoded digest mismatch')
        point_manifest = json.loads((point_stream / f'frame_{frame:03d}.json').read_text())
        point_decoded = decode_motion((point_stream / f'motion_{frame:03d}.bin').read_bytes(), point_state)
        if point_manifest['frame'] != frame or point_decoded.digest().hex() != point_manifest['decoded_state_sha256']:
            raise ValueError(f'{scene} frame {frame}: point-only decoded digest mismatch')
        survivor = decoded.survivor_rows.numpy()
        point_survivor = point_decoded.survivor_rows.numpy()
        if (len(survivor) != len(decoded.xyz) or len(survivor) != len(state.xyz)
                or len(point_survivor) != len(point_decoded.xyz)
                or len(point_survivor) != len(point_state.xyz)
                or not np.array_equal(survivor, point_survivor)
                or not np.array_equal(survivor, np.arange(len(survivor)))):
            raise ValueError(f'{scene} frame {frame}: births/deletions require separate handling')
        extent = float(summary['motion']['region_translation_step_world']) / rel_step
        if not np.isfinite(extent) or extent <= 0:
            raise ValueError('Bad scene extent')
        pos0 = state.xyz.numpy()[survivor].astype(np.float64)
        pos1 = decoded.xyz.numpy()[:len(survivor)].astype(np.float64)
        ref0 = point_state.xyz.numpy()[point_survivor].astype(np.float64)
        ref1 = point_decoded.xyz.numpy()[:len(point_survivor)].astype(np.float64)
        adaptive_displacement = (pos1 - pos0) / extent
        displacement = (ref1 - ref0) / extent
        position_disagreement = np.linalg.norm(ref0 - pos0, axis=1) / extent
        paths = decoded.spatial_paths.numpy()[:len(survivor)]
        opened = decoded.spatial_open.numpy()
        gates = summary['flat_region_diagnostics']['gates']
        eligible = np.zeros(len(opened), dtype=bool)
        for gate in gates:
            node = int(gate['node'])
            if bool(gate['opened']) != bool(opened[node]):
                raise ValueError(f'{scene} frame {frame}: gate diagnostic disagrees with packet')
            eligible[node] = True
        nonzero = np.zeros(len(survivor), dtype=np.float64)
        nonzero[decoded.gs_translation_rows.numpy()] = 1
        magnitude = np.linalg.norm(displacement, axis=1)
        sqnorm = np.einsum('ij,ij->i', displacement, displacement)
        adaptive_mag = np.linalg.norm(adaptive_displacement, axis=1)
        adaptive_sqnorm = np.einsum('ij,ij->i', adaptive_displacement, adaptive_displacement)
        reachable = np.ones(len(survivor), dtype=bool)
        for d in range(1, paths.shape[1]):
            node = paths[:, d-1]
            weights = reachable.astype(np.int64)
            counts = np.bincount(node, weights=weights, minlength=len(opened))
            candidates = np.flatnonzero((counts >= 16) & eligible)
            if len(candidates):
                def summed(values):
                    return np.bincount(node, weights=values * weights, minlength=len(opened))[candidates]
                n = counts[candidates]
                mean_vec = np.stack([summed(displacement[:, k]) / n for k in range(3)], axis=1)
                hetero = np.sqrt(np.maximum(summed(sqnorm) / n - np.einsum('ij,ij->i', mean_vec, mean_vec), 0))
                motion = summed(magnitude) / n
                residual = summed(nonzero) / n
                drift = summed(position_disagreement) / n
                adaptive_mean = np.stack([summed(adaptive_displacement[:, k]) / n for k in range(3)], axis=1)
                adaptive_hetero = np.sqrt(np.maximum(summed(adaptive_sqnorm) / n - np.einsum('ij,ij->i', adaptive_mean, adaptive_mean), 0))
                adaptive_motion = summed(adaptive_mag) / n
                for j, node_id in enumerate(candidates):
                    # Avoid unstable normalized ratios near the quantization grid.
                    ratio = hetero[j] / motion[j] if motion[j] >= 2 * rel_step else ''
                    writer.writerow((scene, frame, d, int(node_id), 'split' if opened[node_id] else 'stop',
                                     int(n[j]), motion[j], hetero[j], ratio, residual[j], drift[j],
                                     adaptive_hetero[j], adaptive_motion[j]))
            reachable &= opened[node]
        state = decoded
        point_state = point_decoded
        if frame % 50 == 0 or frame == max_frame:
            print(f'{scene}: {frame}/{max_frame} ({time.monotonic()-start:.1f}s)', file=sys.stderr, flush=True)


def summarize(csv_path, json_path):
    groups = defaultdict(list)
    with csv_path.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            row['points'] = int(row['points'])
            row['depth'] = int(row['depth'])
            for key in ('mean_motion_norm', 'motion_std_norm', 'nonzero_translation_fraction'):
                row[key] = float(row[key])
            row['heterogeneity_ratio'] = None if row['heterogeneity_ratio'] == '' else float(row['heterogeneity_ratio'])
            size_bin = max(e for e in EDGES if e <= row['points'])
            groups[(row['scene'], row['depth'], size_bin, row['decision'])].append(row)
    result = []
    for (scene, depth, size_bin, decision), rows in sorted(groups.items()):
        item = dict(scene=scene, depth=depth, size_bin_lower=size_bin, decision=decision, node_frames=len(rows),
                    frame_count=len(set(r['frame'] for r in rows)))
        for key in ('points', 'mean_motion_norm', 'motion_std_norm', 'heterogeneity_ratio', 'nonzero_translation_fraction'):
            values = np.asarray([r[key] for r in rows if r[key] is not None], dtype=float)
            item[key] = dict(n=len(values), mean=float(values.mean()), median=float(np.median(values))) if len(values) else None
        result.append(item)
    with json_path.open('x', encoding='utf-8') as f:
        json.dump({'size_bins': list(EDGES), 'groups': result}, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', nargs='+', choices=SCENES, default=SCENES)
    parser.add_argument('--through', type=int, default=299, choices=range(1, 300))
    parser.add_argument('--output-prefix', required=True, type=Path)
    args = parser.parse_args()
    csv_path = Path(str(args.output_prefix) + '.csv')
    json_path = Path(str(args.output_prefix) + '.json')
    if csv_path.exists() or json_path.exists():
        raise FileExistsError('Choose an unused output prefix')
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for scene in args.scenes:
            process_scene(scene, args.through, writer)
    summarize(csv_path, json_path)
    print(f'Wrote {csv_path} and {json_path}', flush=True)


if __name__ == '__main__':
    main()
