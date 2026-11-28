#!/usr/bin/env python3
"""Summarize Stop/Split nodes using separately trained point-only motion.

Within each scene and depth, group by power-of-two point count and mean
motion magnitude; reweight each overlapping group by the smaller count.
This is descriptive and does not establish a causal gate mechanism.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def bucket():
    return dict(n=0, h=0.0, magnitude=0.0, ratio=0.0, ratio_n=0, residual=0.0, drift=0.0)


def add(d, row):
    d['n'] += 1
    d['h'] += float(row['motion_std_norm'])
    d['magnitude'] += float(row['mean_motion_norm'])
    if row['heterogeneity_ratio']:
        d['ratio'] += float(row['heterogeneity_ratio'])
        d['ratio_n'] += 1
    d['residual'] += float(row['nonzero_translation_fraction'])
    d['drift'] += float(row['position_disagreement_norm'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', type=Path)
    p.add_argument('--min-points', type=int, default=16)
    p.add_argument('--frame-from', type=int, default=1)
    p.add_argument('--frame-through', type=int, default=299)
    p.add_argument('--include-low-motion', action='store_true',
                   help='include near-zero motion in absolute variation comparisons')
    args = p.parse_args()
    totals = defaultdict(bucket)
    strata = defaultdict(bucket)
    omitted = defaultdict(int)
    with args.csv.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if not args.frame_from <= int(row['frame']) <= args.frame_through:
                continue
            points = int(row['points'])
            scene, depth, label = row['scene'], int(row['depth']), row['decision']
            if points < args.min_points:
                continue
            if not row['heterogeneity_ratio']:
                omitted[(scene, depth, label)] += 1
                if not args.include_low_motion:
                    continue
            mag = float(row['mean_motion_norm'])
            key = (scene, depth, label)
            add(totals[key], row)
            # Same support size and magnitude within factor 2.
            motion_bin = math.floor(math.log2(mag)) if mag > 0 else -999
            subgroup = (scene, depth, points.bit_length() - 1, motion_bin, label)
            add(strata[subgroup], row)
    result = []
    for scene, depth in sorted({(k[0], k[1]) for k in totals}):
        a, b = totals[(scene, depth, 'stop')], totals[(scene, depth, 'split')]
        item = dict(scene=scene, depth=depth)
        for label, group in [('stop', a), ('split', b)]:
            item[label] = dict(n=group['n'], low_motion=omitted[(scene, depth, label)],
                               excluded_low_motion=0 if args.include_low_motion else omitted[(scene, depth, label)],
                               **{k: group[k] / group['n'] if group['n'] else None
                                  for k in ('h', 'magnitude', 'residual', 'drift')},
                               ratio=group['ratio'] / group['ratio_n'] if group['ratio_n'] else None)
        acc = {'n': 0, 'strata': 0, 'ratio_weight': 0, 'stop_h': 0., 'split_h': 0.,
               'stop_magnitude': 0., 'split_magnitude': 0.,
               'stop_drift': 0., 'split_drift': 0.,
               'stop_ratio': 0., 'split_ratio': 0., 'stop_residual': 0., 'split_residual': 0.}
        pair_keys = {(k[2], k[3]) for k in strata if k[0] == scene and k[1] == depth}
        for count_bin, mag_bin in pair_keys:
            x = strata[(scene, depth, count_bin, mag_bin, 'stop')]
            y = strata[(scene, depth, count_bin, mag_bin, 'split')]
            if not x['n'] or not y['n']:
                continue
            w = min(x['n'], y['n'])
            acc['n'] += w
            acc['strata'] += 1
            for name in ('h', 'magnitude', 'residual', 'drift'):
                acc['stop_' + name] += w * x[name] / x['n']
                acc['split_' + name] += w * y[name] / y['n']
            ratio_weight = min(x['ratio_n'], y['ratio_n'])
            if ratio_weight:
                acc['ratio_weight'] += ratio_weight
                acc['stop_ratio'] += ratio_weight * x['ratio'] / x['ratio_n']
                acc['split_ratio'] += ratio_weight * y['ratio'] / y['ratio_n']
        n = acc['n']
        item['matched'] = {'pair_weight': n, 'overlap_strata': acc['strata'],
                           'stop_coverage': n / a['n'] if a['n'] else None,
                           'split_coverage': n / b['n'] if b['n'] else None,
                           'ratio_weight': acc['ratio_weight'],
                           **{k: acc[k] / n if n else None for k in acc
                              if k not in ('n', 'strata', 'ratio_weight', 'stop_ratio', 'split_ratio')},
                           **{k: acc[k] / acc['ratio_weight'] if acc['ratio_weight'] else None
                              for k in ('stop_ratio', 'split_ratio')}}
        result.append(item)
    print(json.dumps({'min_points': args.min_points, 'frame_from': args.frame_from,
                      'frame_through': args.frame_through, 'include_low_motion': args.include_low_motion,
                      'comparison': result}, indent=2))


if __name__ == '__main__':
    main()
