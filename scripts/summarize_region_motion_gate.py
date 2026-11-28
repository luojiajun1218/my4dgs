#!/usr/bin/env python3
"""Summarize the read-only Stop/Split node CSV, with support matching.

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
    return dict(n=0, h=0.0, magnitude=0.0, ratio=0.0, residual=0.0)


def add(d, row):
    d['n'] += 1
    d['h'] += float(row['motion_std_norm'])
    d['magnitude'] += float(row['mean_motion_norm'])
    d['ratio'] += float(row['heterogeneity_ratio'])
    d['residual'] += float(row['nonzero_translation_fraction'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', type=Path)
    p.add_argument('--min-points', type=int, default=16)
    args = p.parse_args()
    totals = defaultdict(bucket)
    strata = defaultdict(bucket)
    omitted = defaultdict(int)
    with args.csv.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            points = int(row['points'])
            scene, depth, label = row['scene'], int(row['depth']), row['decision']
            if points < args.min_points:
                continue
            if not row['heterogeneity_ratio']:
                omitted[(scene, depth, label)] += 1
                continue
            mag = float(row['mean_motion_norm'])
            key = (scene, depth, label)
            add(totals[key], row)
            # Same support size and magnitude within factor 2.
            subgroup = (scene, depth, points.bit_length() - 1, math.floor(math.log2(mag)), label)
            add(strata[subgroup], row)
    result = []
    for scene, depth in sorted({(k[0], k[1]) for k in totals}):
        a, b = totals[(scene, depth, 'stop')], totals[(scene, depth, 'split')]
        item = dict(scene=scene, depth=depth)
        for label, group in [('stop', a), ('split', b)]:
            item[label] = dict(n=group['n'], excluded_low_motion=omitted[(scene, depth, label)],
                               **{k: group[k] / group['n'] if group['n'] else None
                                  for k in ('h', 'magnitude', 'ratio', 'residual')})
        acc = {'n': 0, 'strata': 0, 'stop_h': 0., 'split_h': 0.,
               'stop_magnitude': 0., 'split_magnitude': 0.,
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
            for name in ('h', 'magnitude', 'ratio', 'residual'):
                acc['stop_' + name] += w * x[name] / x['n']
                acc['split_' + name] += w * y[name] / y['n']
        n = acc['n']
        item['matched'] = {'pair_weight': n, 'overlap_strata': acc['strata'],
                           'stop_coverage': n / a['n'] if a['n'] else None,
                           'split_coverage': n / b['n'] if b['n'] else None,
                           **{k: acc[k] / n if n else None for k in acc if k not in ('n', 'strata')}}
        result.append(item)
    print(json.dumps({'min_points': args.min_points, 'comparison': result}, indent=2))


if __name__ == '__main__':
    main()
