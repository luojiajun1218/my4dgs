#!/usr/bin/env python3
"""Summarize node-level same-motion Stop/Split proxy counterfactuals.

Counts are node-frame observations, with nested subtrees. Summed byte deltas
must not be interpreted as a simultaneous whole-sequence saving.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, nargs='+')
    args = parser.parse_args()
    groups = defaultdict(list)
    seen = set()
    for path in args.csv:
        with path.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                identity = (r['scene'], r['frame'], r['depth'], r['node'])
                if identity in seen:
                    raise ValueError(f'Duplicate node-frame observation: {identity}')
                seen.add(identity)
                groups[(r['scene'], int(r['depth']))].append(r)
    report = []
    for (scene, depth), rows in sorted(groups.items()):
        valid = [r for r in rows if r['valid'] == '1']
        frames = defaultdict(list)
        for r in valid:
            r['delta'] = int(r['stop_minus_split'])
            frames[int(r['frame'])].append(r)
        if not valid:
            continue
        v = lambda name: [float(r[name]) for r in valid]
        delta = [r['delta'] for r in valid]
        report.append(dict(scene=scene, depth=depth, observations=len(rows), valid=len(valid),
            invalid=len(rows)-len(valid), represented_frames=len(frames),
            split_cheaper=sum(d > 0 for d in delta), stop_cheaper=sum(d < 0 for d in delta),
            tie=sum(d == 0 for d in delta),
            node_fraction_split_cheaper=mean(d > 0 for d in delta),
            frame_mean_fraction_split_cheaper=mean(mean(r['delta'] > 0 for r in values)
                                                  for values in frames.values()),
            mean_delta_bytes=mean(delta), median_delta_bytes=median(delta),
            mean_split_region_bytes=mean(v('split_region_bytes')),
            mean_split_point_bytes=mean(v('split_point_bytes')),
            mean_stop_region_bytes=mean(v('stop_region_bytes')),
            mean_stop_point_bytes=mean(v('stop_point_bytes')),
            mean_points=mean(v('points')),
            max_position_difference_world=max(v('max_position_diff_world')),
            max_rotation_vector_difference_rad=max(v('max_rotation_vector_diff_rad'))))
    print(json.dumps({'description': __doc__, 'by_scene_depth': report}, indent=2))


if __name__ == '__main__':
    main()
