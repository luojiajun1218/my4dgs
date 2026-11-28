#!/usr/bin/env python3
"""Compare an encoded Split subtree to same-motion Stop counterfactuals.

Replays all baseline motion packets, preserves every Gaussian's integer total
translation/rotation, and exactly minimizes the local training raw-block proxy
for the Stop representation subject to int16 limits. Appearance is not evaluated.
"""
import argparse
import csv
import json
import struct
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.model.frame_stream_decode import decode_motion, uncompressed_motion_packet
from pipeline.model.frame_stream_encode import encode_motion, compress_motion_packet
from pipeline.model.frame_stream_format import DecodedState, _IntegerReader

SCENES = ('coffee_martini', 'cook_spinach', 'cut_roasted_beef',
          'flame_salmon', 'flame_steak', 'sear_steak')
FIELDS = ('scene', 'frame', 'depth', 'node', 'points', 'valid', 'reason',
          'split_region_bytes', 'split_point_bytes', 'stop_region_bytes', 'stop_point_bytes',
          'stop_minus_split', 'stop_method', 'max_position_diff_world', 'max_rotation_vector_diff_rad')


def node_depths(parents):
    depth = np.zeros(len(parents), dtype=np.int8)
    start, width, level = 1, 8, 1
    while start < len(parents):
        end = min(start + width, len(parents))
        depth[start:end] = level
        start, width, level = end, width * 8, level + 1
    return depth


def cumulative(values, parents, depth):
    result = values.astype(np.int32).copy()
    for level in range(1, int(depth.max()) + 1):
        mask = depth == level
        result[mask] += result[parents[mask]]
    return result


def row_price(values, index_bytes):
    t = np.any(values[..., :3] != 0, axis=-1)
    r = np.any(values[..., 3:] != 0, axis=-1)
    return (t | r) * (index_bytes + 1) + 6 * (t.astype(np.int32) + r.astype(np.int32))


def optimal_stop(target, ancestor, encoded_parent, index_bytes):
    """Exact optimum for the local T/R block proxy, with int16 constraints.

    The point contribution for a pair (T, R) is 14*N minus six bytes per
    matching T or R block minus two additional bytes per jointly matching row.
    Between the finitely many observed block values, all nonmatching values
    have identical point cost; the ancestor equality controls regional cost.
    Thus the optimum occurs among observed pairs or independent marginal
    maxima for each of the four ancestor-equality categories.
    """
    target = target.astype(np.int64, copy=False)
    ancestor = ancestor.astype(np.int64, copy=False)
    lower = np.maximum(target.max(axis=0) - 32767, ancestor - 32768)
    upper = np.minimum(target.min(axis=0) + 32768, ancestor + 32767)
    if np.any(lower > upper):
        return None
    tu, ti, tc = np.unique(target[:, :3], axis=0, return_inverse=True, return_counts=True)
    ru, ri, rc = np.unique(target[:, 3:], axis=0, return_inverse=True, return_counts=True)
    t_ok = np.all((tu >= lower[:3]) & (tu <= upper[:3]), axis=1)
    r_ok = np.all((ru >= lower[3:]) & (ru <= upper[3:]), axis=1)
    pair_id = ti.astype(np.int64) * len(ru) + ri
    keys, pc = np.unique(pair_id, return_counts=True)
    kt, kr = keys // len(ru), keys % len(ru)
    mask = t_ok[kt] & r_ok[kr]
    proposals = [np.asarray(encoded_parent, dtype=np.int64)]
    if np.any(mask):
        kt, kr, pc = kt[mask], kr[mask], pc[mask]
        dt = np.any(tu[kt] != ancestor[:3], axis=1)
        dr = np.any(ru[kr] != ancestor[3:], axis=1)
        regional = (dt | dr) * (index_bytes + 1) + 6 * (dt.astype(np.int32) + dr.astype(np.int32))
        score = 6 * tc[kt] + 6 * rc[kr] + 2 * pc - regional
        best = int(np.argmax(score))
        proposals.append(np.r_[tu[kt[best]], ru[kr[best]]])

    def class_max(unique, counts, feasible, lo, hi, base):
        result = {}
        for changed in (False, True):
            differing = np.any(unique != base, axis=1)
            pool = np.flatnonzero(feasible & (differing == changed))
            if len(pool):
                idx = pool[np.argmax(counts[pool])]
                result[changed] = unique[idx]
            if not changed and np.all((base >= lo) & (base <= hi)):
                result[False] = base
            if changed and True not in result:
                closest = np.clip(base, lo, hi).copy()
                if np.array_equal(closest, base):
                    for k in range(3):
                        if closest[k] < hi[k]:
                            closest[k] += 1
                            break
                        if closest[k] > lo[k]:
                            closest[k] -= 1
                            break
                if not np.array_equal(closest, base):
                    result[True] = closest
        return result

    t_choice = class_max(tu, tc, t_ok, lower[:3], upper[:3], ancestor[:3])
    r_choice = class_max(ru, rc, r_ok, lower[3:], upper[3:], ancestor[3:])
    proposals.extend(np.r_[t, r] for t in t_choice.values() for r in r_choice.values())
    result = None
    for q in proposals:
        if np.any(q < lower) or np.any(q > upper):
            continue
        delta, residual = q - ancestor, target - q
        region_cost = int(row_price(delta, index_bytes))
        point_cost = int(row_price(residual, 1).sum())
        cost = region_cost + point_cost
        if result is None or cost < result[0]:
            result = (cost, 'exact_raw_block', delta.astype(np.int32), residual.astype(np.int32),
                      q.astype(np.int32), region_cost, point_cost)
    return result


def read_symbols(packet):
    sections = {}
    raw = uncompressed_motion_packet(packet, sparse_sections=sections)
    if len(sections) != 2:
        raise ValueError('Expected planar spatial packet with two sections')
    reader = _IntegerReader(raw)
    magic = bytes(reader.take(4))
    if magic not in (b'SPG2', b'SPG6'):
        raise ValueError('Expected parent-relative spatial motion packet')
    reader.take(32)
    frame, regions, points, births = [reader.integer() for _ in range(4)]
    extent, rstep, rrot, pstep, prot = struct.unpack('<5d', reader.take(40))
    if births or rstep != pstep or rrot != prot:
        raise ValueError('Need no births and identical region/point quantization grids')
    region, point = [sections[k] for k in sorted(sections)]
    if region[1] != regions - 1 or point[1] != points:
        raise ValueError('Sparse section sizes do not match header')
    reg = np.zeros((regions, 6), dtype=np.int32)
    gs = np.zeros((points, 6), dtype=np.int32)
    reg[region[2] + 1, :3], reg[region[4] + 1, 3:] = region[3], region[5]
    gs[point[2], :3], gs[point[4], 3:] = point[3], point[5]
    birth_steps = struct.unpack('<2d', raw[-32:-16]) if magic == b'SPG6' else None
    return raw, (frame, extent, rstep, rrot, pstep, prot, birth_steps), reg, gs


def encode_check(state, decoded, original_raw, header, reg, gs, node, point_ids, stop_delta, new_residual, anc):
    frame, extent, rstep, rrot, pstep, prot, birth_steps = header
    rows = decoded.survivor_rows
    empty_rows = torch.empty(0, dtype=torch.long)
    empty_xyz = torch.empty((0, 3), dtype=torch.float32)
    empty_rot = torch.empty((0, 4), dtype=torch.float32)
    def encode(r, p, owner, gates):
        return encode_motion(state, frame, extent, rows, torch.from_numpy(owner.copy()).long(),
            decoded.parents, torch.from_numpy(r[:, :3].copy()).short(), torch.from_numpy(r[:, 3:].copy()).short(),
            torch.from_numpy(p[:, :3].copy()).short(), torch.from_numpy(p[:, 3:].copy()).short(),
            empty_rows, empty_xyz, empty_rot, rstep, rrot, compression='none',
            gs_translation_step_extent=pstep, gs_rotation_step_rad=prot,
            spatial_open=torch.from_numpy(gates.copy()).bool(), spatial_relative=True,
            birth_pose_steps=birth_steps)
    owner = decoded.owner.numpy().copy()
    gates = decoded.spatial_open.numpy().copy()
    reproduced = encode(reg, gs, owner, gates)
    if reproduced != original_raw:
        raise ValueError('Encoded baseline raw bytes differ from stored packet')
    alt_reg, alt_gs, alt_owner, alt_gates = reg.copy(), gs.copy(), owner.copy(), gates.copy()
    descendant_ids = np.flatnonzero(anc == node)
    descendant_ids = descendant_ids[descendant_ids != node]
    alt_reg[descendant_ids] = 0
    alt_reg[node] = stop_delta
    alt_gs[point_ids] = new_residual
    alt_owner[point_ids] = node
    alt_gates[node] = False
    alt_raw = encode(alt_reg, alt_gs, alt_owner, alt_gates)
    alt = decode_motion(alt_raw, state)
    pos_err = float(torch.max(torch.abs(alt.xyz - decoded.xyz)))
    rot_err = float(torch.max(torch.abs(alt.rotation - decoded.rotation)))
    return dict(node=int(node), original_raw=len(original_raw), stop_raw=len(alt_raw),
                original_compressed=len(compress_motion_packet(original_raw, 'auto')),
                stop_compressed=len(compress_motion_packet(alt_raw, 'auto')),
                position_max_abs=pos_err, quaternion_max_abs=rot_err)


def process_scene(scene, through, writer, verify):
    torch.set_num_threads(2)
    root = ROOT / 'output/baseline' / scene
    stream = root / 'frame_storage/rigid_tree'
    with np.load(stream / 'reference_frame0.npz', allow_pickle=False) as data:
        state = DecodedState.from_reference(data)
    parent = state.parents.numpy()
    depth = node_depths(parent)
    anc_by_depth = {}
    for d in range(1, 5):
        cur = np.arange(len(parent))
        for _ in range(5 - d):
            mask = depth[cur] > d
            cur[mask] = parent[cur[mask]]
        anc_by_depth[d] = cur
    index_bytes = np.ones(len(parent), dtype=np.int32)
    ids = np.arange(len(parent) - 1)
    index_bytes[1:] = 1 + (ids >= 128).astype(np.int32) + (ids >= 16384).astype(np.int32)
    audits = []
    started = time.monotonic()
    for frame in range(1, through + 1):
        summary = json.loads((root / 'frame_summary' / f'frame_{frame:03d}.json').read_text())
        manifest = json.loads((stream / f'frame_{frame:03d}.json').read_text())
        packet = (stream / f'motion_{frame:03d}.bin').read_bytes()
        raw, header, reg, gs = read_symbols(packet)
        decoded = decode_motion(packet, state)
        if frame != header[0] or decoded.digest().hex() != manifest['decoded_state_sha256']:
            raise ValueError(f'{scene} frame {frame}: digest mismatch')
        rows = decoded.survivor_rows.numpy()
        if len(rows) != len(state.xyz) or len(rows) != len(decoded.xyz) or not np.array_equal(rows, np.arange(len(rows))):
            raise ValueError('Only fixed identities without births/deletions are supported')
        paths, opened = decoded.spatial_paths.numpy(), decoded.spatial_open.numpy()
        owners = decoded.owner.numpy()
        reg_abs = cumulative(reg, parent, depth)
        total = reg_abs[owners] + gs
        region_price = row_price(reg, index_bytes)
        point_price = row_price(gs, 1)
        gates = summary['flat_region_diagnostics']['gates']
        eligible = np.zeros(len(parent), dtype=bool)
        for g in gates:
            node = int(g['node'])
            if bool(g['opened']) != bool(opened[node]):
                raise ValueError('Gate state does not match diagnostics')
            eligible[node] = True
        reach = np.ones(len(rows), dtype=bool)
        for d in range(1, 5):
            nodes = paths[:, d - 1]
            counts = np.bincount(nodes[reach], minlength=len(parent))
            selected = np.flatnonzero((counts >= 16) & eligible & opened)
            desc_price = np.bincount(anc_by_depth[d][depth > d], weights=region_price[depth > d], minlength=len(parent))
            order = np.argsort(nodes, kind='stable')
            sorted_nodes = nodes[order]
            starts = np.searchsorted(sorted_nodes, selected, side='left')
            ends = np.searchsorted(sorted_nodes, selected, side='right')
            for node, begin, end in zip(selected, starts, ends):
                indices = order[begin:end]
                if not reach[indices].all() or len(indices) != counts[node]:
                    raise ValueError('Candidate membership is not reachable')
                target = total[indices]
                ancestor = reg_abs[parent[node]]
                best = optimal_stop(target, ancestor, reg_abs[node], index_bytes[node])
                split_r = int(region_price[node] + desc_price[node])
                split_p = int(point_price[indices].sum())
                if best is None:
                    writer.writerow((scene, frame, d, int(node), len(indices), 0, 'int16_overflow', split_r, split_p, '', '', '', '', '', ''))
                    continue
                _, method, delta, residual, q, stop_r, stop_p = best
                if not np.array_equal(q + residual, target):
                    raise ValueError('Integer total motion not preserved')
                t_step = np.float32(header[1] * header[2])
                r_step = np.float32(header[3])
                prior_xyz = state.xyz.numpy()[indices]
                expected = np.add(np.add(prior_xyz, np.float32(q[:3]) * t_step, dtype=np.float32),
                                  residual[:, :3].astype(np.float32) * t_step, dtype=np.float32)
                position_diff = float(np.max(np.abs(expected - decoded.xyz.numpy()[indices])))
                orig_rot = (reg_abs[owners[indices], 3:].astype(np.float32) * r_step + gs[indices, 3:].astype(np.float32) * r_step)
                stop_rot = (q[3:].astype(np.float32) * r_step + residual[:, 3:].astype(np.float32) * r_step)
                rot_diff = float(np.max(np.abs(orig_rot - stop_rot)))
                writer.writerow((scene, frame, d, int(node), len(indices), 1, '', split_r, split_p,
                                 stop_r, stop_p, stop_r + stop_p - split_r - split_p,
                                 method, position_diff, rot_diff))
                if verify and not audits:
                    audits.append(encode_check(state, decoded, raw, header, reg, gs, int(node), indices, delta, residual,
                                               anc_by_depth[d]))
            reach &= opened[nodes]
        state = decoded
        if frame % 50 == 0 or frame == through:
            print(f'{scene}: {frame}/{through} ({time.monotonic()-started:.1f}s)', file=sys.stderr, flush=True)
    return audits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes', nargs='+', choices=SCENES, default=SCENES)
    p.add_argument('--through', type=int, default=299, choices=range(1, 300))
    p.add_argument('--verify-encode', action='store_true', help='re-encode one Stop case per scene')
    p.add_argument('--output-prefix', type=Path, required=True)
    args = p.parse_args()
    csv_path, json_path = Path(str(args.output_prefix) + '.csv'), Path(str(args.output_prefix) + '.json')
    if csv_path.exists() or json_path.exists():
        raise FileExistsError('Choose an unused output prefix')
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    checks = {}
    with csv_path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for scene in args.scenes:
            checks[scene] = process_scene(scene, args.through, writer, args.verify_encode)
    groups = {}
    with csv_path.open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            key = r['scene'] + '/' + r['depth']
            groups.setdefault(key, []).append(r)
    out = {}
    for key, rows in groups.items():
        valid = [r for r in rows if r['valid'] == '1']
        changes = [int(r['stop_minus_split']) for r in valid]
        out[key] = dict(total_nodes=len(rows), valid_nodes=len(valid), overflow_nodes=len(rows) - len(valid),
                        split_saves=sum(v > 0 for v in changes), stop_saves=sum(v < 0 for v in changes),
                        tie=sum(v == 0 for v in changes),
                        mean_stop_minus_split=mean(changes) if changes else None,
                        sum_stop_minus_split=sum(changes),
                        methods={'exact_raw_block': sum(r['stop_method'] == 'exact_raw_block' for r in valid)},
                        max_position_diff_world=max((float(r['max_position_diff_world']) for r in valid), default=None),
                        max_rotation_vector_diff_rad=max((float(r['max_rotation_vector_diff_rad']) for r in valid), default=None))
    with json_path.open('x', encoding='utf-8') as f:
        json.dump(dict(summary=out, checks=checks), f, indent=2)
    print(f'Wrote {csv_path} and {json_path}', flush=True)


if __name__ == '__main__':
    main()
