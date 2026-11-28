#!/usr/bin/env python3
"""Read-only audit of the regional and point parts of saved motion packets.

Run from repo root in ReConGS. Raw section bytes are before joint compression;
they must not be treated as the component sizes of the final compressed file.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.model.frame_stream_decode import uncompressed_motion_packet

SCENES = ('coffee_martini', 'cook_spinach', 'cut_roasted_beef',
          'flame_salmon', 'flame_steak', 'sear_steak')
MODES = ('baseline', 'depth1', 'depth2', 'depth3', 'depth4', 'depth5', 'zero')
KEYS = ('region_raw', 'point_raw', 'overhead_raw', 'raw_total', 'compressed',
        'region_rows', 'point_rows', 'points', 'point_translation_blocks', 'point_rotation_blocks')


def run_dir(scene, mode):
    if mode == 'baseline':
        return Path('output/baseline') / scene
    if mode == 'zero':
        path = Path('output/storage zero') / scene
    else:
        path = Path('output/depth0-5') / scene / mode
    found = [p for p in path.iterdir() if p.is_dir() and (p / 'frame_storage/rigid_tree').is_dir()]
    if len(found) != 1:
        raise ValueError(f'Expected one run in {path}, found {found}')
    return found[0]


def process(task):
    scene, mode, frame = task
    root = run_dir(scene, mode)
    packet = (root / 'frame_storage/rigid_tree' / f'motion_{frame:03}.bin').read_bytes()
    sections = {}
    raw = uncompressed_motion_packet(packet, sparse_sections=sections)
    if len(sections) != 2:
        raise ValueError(f'Unsupported packet format: {scene}, {mode}, {frame}')
    region, point = [sections[k] for k in sorted(sections)]
    def union_count(section):
        return len(set(section[2].tolist()) | set(section[4].tolist()))
    raw_region, raw_point = region[0], point[0]
    if raw_region + raw_point > len(raw):
        raise ValueError('Invalid segment lengths')
    return dict(region_raw=raw_region, point_raw=raw_point,
                overhead_raw=len(raw) - raw_region - raw_point,
                raw_total=len(raw), compressed=len(packet),
                region_rows=union_count(region), point_rows=union_count(point),
                points=point[1], point_translation_blocks=len(point[2]),
                point_rotation_blocks=len(point[4]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=30, choices=(30, 299),
                        help='30 evenly spaced frames including endpoints, or all 299')
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    frames = [round(1 + i * 298 / (args.frames - 1)) for i in range(args.frames)]
    assert len(set(frames)) == args.frames and frames[0] == 1 and frames[-1] == 299
    tasks = [(scene, mode, frame) for mode in args.modes for scene in SCENES for frame in frames]
    rows = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for (scene, mode, frame), values in zip(tasks, pool.map(process, tasks)):
            rows.setdefault(mode, {}).setdefault(scene, []).append(values)
    result = {'frames_per_scene': frames, 'per_scene': {}, 'means': {}}
    for mode, scenes in rows.items():
        result['per_scene'][mode] = {scene: {key: mean(r[key] for r in values) for key in KEYS}
                                     for scene, values in scenes.items()}
        result['means'][mode] = {key: mean(result['per_scene'][mode][scene][key] for scene in SCENES)
                                 for key in KEYS}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
