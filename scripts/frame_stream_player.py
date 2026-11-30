"""顺序解码帧码流，并维护供渲染器使用的播放状态。

GPUStream 从共享首帧开始读取各帧更新，维护 GPU 上的 GS 属性并提供渲染视图；
命令行支持 CPU 参考解码、GPU 状态核对及导出指定帧。码流格式和基础解码逻辑
由 pipeline.model.frame_stream_format 和 frame_stream_decode 负责。
"""


import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.model.frame_stream_decode import (
    decode_frame, replay,
    parse_motion_packet_sparse, parse_opacity_packet_sparse,
    parse_full_attribute_packet_sparse, parse_regional_full_packet_sparse,
)
from pipeline.model.frame_stream_format import (
    RAW_FIELDS, FIELDS, reference_digest, DecodedState, _validate_state,
    SATURATION_LOGIT_THRESHOLD, SATURATED_ALPHA_SCALE, _step,
)
from pipeline.model.rigid_residual_tree import quaternion_multiply, rotation_vector_quaternion
from pipeline.model.spatial_region_gate import (
    spatial_accumulate, spatial_owner, _indexed_nearest_supported_leaves,
)


def physical_covariance(scale, rotation, modifier=1.):
    """Compute the covariance needed to render a decoded Gaussian state."""
    w, x, y, z = F.normalize(rotation, dim=-1).unbind(-1)
    matrix = torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).reshape(-1, 3, 3)
    basis = matrix * (scale * modifier)[:, None, :]
    covariance = basis @ basis.transpose(1, 2)
    return covariance[:, (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]


class StreamView:
    def __init__(self, values, sh_degree):
        self.values=values
        self.active_sh_degree=sh_degree
        self.max_sh_degree=sh_degree

    @property
    def get_xyz(self): return self.values['xyz']
    @property
    def get_rotation(self): return self.values['rotation']
    @property
    def get_scaling(self): return self.values['scaling']
    @property
    def get_opacity(self): return self.values['opacity']
    @property
    def get_features(self): return self.values['features']
    def get_covariance(self, scaling_modifier=1.):
        return physical_covariance(self.get_scaling,self.get_rotation,scaling_modifier)


class GPUStream:
    """Keep immutable attributes in stable-ID banks, update only changed rows."""
    @torch.no_grad()
    def __init__(self, reference_state, raw, *, capacity, device='cuda', verify_cpu=False):
        _validate_state(reference_state)
        if reference_state.frame_index != 0 or reference_state.spatial_centers is None:
            raise ValueError('GPU stream needs the spatial frame0 reference')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for incremental GPU streaming')
        if capacity < len(reference_state.xyz):
            raise ValueError('Insufficient stable-ID bank capacity')
        self.reference = reference_state
        self.verify_cpu = bool(verify_cpu)
        self._portable_state = reference_state if self.verify_cpu else None
        self._portable_raw = ({name: value.detach().cpu().clone() for name, value in raw.items()}
                              if self.verify_cpu else None)
        self.depth = reference_state.spatial_paths.shape[1]
        self.rest = raw['sh_rest'].shape[1]
        side = math.isqrt(1 + self.rest)
        self.sh_degree = side - 1
        if side * side != 1 + self.rest or not 0 <= self.sh_degree <= 3:
            raise ValueError('GPU stream requires a complete SH0-SH3 coefficient set')
        count = len(reference_state.xyz)
        shapes = dict(xyz=(count, 3), rotation=(count, 4), logscale=(count, 3), opacity=(count, 1),
                      sh_dc=(count, 1, 3), sh_rest=(count, self.rest, 3))
        if any(raw[name].dtype != torch.float32 or tuple(raw[name].shape) != shape or
               not bool(torch.isfinite(raw[name]).all()) for name, shape in shapes.items()):
            raise ValueError('Reference raw attributes need aligned finite float32 fields')
        self.device = torch.device(device)
        self.capacity = int(capacity)
        self.ids = np.arange(len(reference_state.xyz), dtype=np.int64)
        self._dense_ids = True
        self.next_uid = len(self.ids)
        self.frame = 0
        self.expected_digest = reference_state.digest() if self.verify_cpu else None
        self.xyz_bank = torch.empty((capacity, 3), device=self.device)
        self.xyz_bank[:len(self.ids)].copy_(raw['xyz'])
        self.attribute_bank = {name: torch.empty(shape, device=self.device) for name, shape in
            dict(rotation=(capacity, 4), scaling=(capacity, 3), opacity=(capacity, 1),
                 features=(capacity, 1 + self.rest, 3)).items()}
        self.raw_attribute_bank = {
            name: torch.empty((capacity, *raw[name].shape[1:]), dtype=raw[name].dtype,
                              device=self.device)
            for name in ('rotation', 'logscale', 'opacity', 'sh_dc', 'sh_rest')
        }
        for name, bank in self.raw_attribute_bank.items():
            bank[:count].copy_(raw[name])
        # Static spatial routing tables kept resident on GPU for fast per-frame routing.
        self._gpu_parents = reference_state.parents.to(self.device, dtype=torch.long)
        self._gpu_centers = reference_state.spatial_centers.to(self.device, dtype=torch.float32)
        self._region_count = len(reference_state.parents)
        self._level_offsets = [sum(8 ** lvl for lvl in range(level)) for level in range(1, self.depth + 1)]
        self._has_outlier_routing = reference_state.spatial_support_ball is not None
        if self._has_outlier_routing:
            ball = reference_state.spatial_support_ball.detach().cpu().double()
            self._gpu_ball_center = ball[:3].to(self.device)
            self._ball_radius = float(ball[3])
            self._leaf_centers_cpu = reference_state.spatial_leaf_centers
            self._leaf_nodes_np = reference_state.spatial_leaf_nodes.detach().cpu().numpy()
            self._first_leaf = sum(8 ** level for level in range(self.depth))
            self._outlier_offsets = np.array(self._level_offsets, dtype=np.int64)
            self._outlier_shifts = 3 * np.arange(self.depth - 1, -1, -1)
        # Keep double-buffered slots only when non-dense IDs or state capture need them;
        # under dense IDs, _view() directly exposes slices of xyz_bank / attribute_bank with zero copy.
        self.slots = None
        self.slot = 0
        self._gpu_ids = torch.arange(count, device=self.device, dtype=torch.long)
        self._gpu_owner = reference_state.owner.to(self.device, dtype=torch.long)
        self._gpu_paths = reference_state.spatial_paths.to(self.device, dtype=torch.long)
        self.last_open = reference_state.spatial_open.clone()
        self.last_sources = np.empty(0, np.int64)
        self.last_survivors = np.arange(len(self.ids), dtype=np.int64)
        self.attribute_bank['rotation'][:count].copy_(F.normalize(self.raw_attribute_bank['rotation'][:count], dim=-1))
        self.attribute_bank['scaling'][:count].copy_(self.raw_attribute_bank['logscale'][:count].exp())
        self.attribute_bank['opacity'][:count].copy_(self.raw_attribute_bank['opacity'][:count].sigmoid())
        self.attribute_bank['features'][:count, :1, :].copy_(self.raw_attribute_bank['sh_dc'][:count])
        if self.rest:
            self.attribute_bank['features'][:count, 1:, :].copy_(self.raw_attribute_bank['sh_rest'][:count])
        self.view = self._view()

    def _ensure_slots(self):
        if self.slots is not None:
            return
        self.slots = []
        for _ in range(2):
            self.slots.append(dict(
                ids=torch.empty(self.capacity, device=self.device, dtype=torch.long),
                xyz=torch.empty((self.capacity, 3), device=self.device),
                owner=torch.empty(self.capacity, device=self.device, dtype=torch.long),
                paths=torch.empty((self.capacity, self.depth), device=self.device, dtype=torch.long),
                **{name: torch.empty_like(value) for name, value in self.attribute_bank.items()}))
        n = len(self.ids)
        self.slots[self.slot]['ids'][:n].copy_(self._gpu_ids)
        self.slots[self.slot]['xyz'][:n].copy_(self.xyz_bank[:n] if self._dense_ids else self.xyz_bank.index_select(0, self._gpu_ids))
        self.slots[self.slot]['owner'][:n].copy_(self._gpu_owner)
        self.slots[self.slot]['paths'][:n].copy_(self._gpu_paths)

    def _upload(self, array):
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        return tensor.to(self.device, non_blocking=True)

    def _gpu_route_paths(self, xyz):
        """Route float32 positions through the static spatial octree on GPU."""
        n = len(xyz)
        parent = torch.zeros(n, dtype=torch.long, device=self.device)
        codes = torch.zeros(n, dtype=torch.long, device=self.device)
        paths = torch.empty((n, self.depth), dtype=torch.long, device=self.device)
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        centers = self._gpu_centers
        for level, offset in enumerate(self._level_offsets):
            planes = centers[parent]
            octant = ((x >= planes[:, 0]).long()
                      | ((y >= planes[:, 1]).long() << 1)
                      | ((z >= planes[:, 2]).long() << 2))
            codes = (codes << 3) | octant
            parent = offset + codes
            paths[:, level] = parent
        if self._has_outlier_routing:
            diff = xyz.double() - self._gpu_ball_center
            far_mask = torch.linalg.norm(diff, dim=1) > self._ball_radius
            far_idx = torch.nonzero(far_mask, as_tuple=False).flatten()
            if far_idx.numel():
                far_pts = xyz.index_select(0, far_idx).cpu().numpy().astype(np.float64)
                nearest = _indexed_nearest_supported_leaves(
                    far_pts, self._leaf_centers_cpu, self._leaf_nodes_np) - self._first_leaf
                far_paths = self._outlier_offsets + np.right_shift(nearest[:, None], self._outlier_shifts)
                paths.index_copy_(0, far_idx, torch.from_numpy(far_paths).to(self.device))
        return paths

    @staticmethod
    def _gpu_alpha_update(selected, symbols, step, mode):
        def alpha_update(value, sym, amount, *, canonical=False):
            alpha = value.double().sigmoid().float() if canonical else value.sigmoid()
            target = (alpha + sym * amount).clamp(0., 1.)
            precise = target.double()
            middle = (precise.log() - torch.log1p(-precise)).float()
            return torch.where(target <= 0, -100., torch.where(target >= 1, 100., middle))

        if mode == 'alpha_canonical':
            return alpha_update(selected, symbols, step, canonical=True)
        if mode == 'alpha':
            return alpha_update(selected, symbols, step)
        if mode == 'saturated_alpha':
            alpha_value = alpha_update(selected, symbols, _step(_step(step) * SATURATED_ALPHA_SCALE))
            return torch.where(selected >= SATURATION_LOGIT_THRESHOLD, alpha_value, selected + symbols * step)
        return selected + symbols * step

    @torch.no_grad()
    def _advance_gpu_fast(self, directory, frame, manifest):
        """Incremental GPU-only decoding: sparse packet parse + in-place GPU updates."""
        motion_packet = (directory / f'motion_{frame:03d}.bin').read_bytes()
        motion = parse_motion_packet_sparse(motion_packet, frame, self._region_count, len(self.ids))
        if motion is None:
            return False
        prior_n = len(self.ids)
        count = motion['count']
        deleted = motion['deleted']
        all_survive = deleted is None
        dense_ids = self._dense_ids and all_survive
        if all_survive:
            surviving_rows_np = self.last_survivors if len(self.last_survivors) == count else np.arange(count, dtype=np.int64)
            ids = self.ids
            gpu_ids = self._gpu_ids
            xyz_cur = self.xyz_bank[:count] if dense_ids else self.xyz_bank.index_select(0, gpu_ids)
            rot_cur = self.raw_attribute_bank['rotation'][:count] if dense_ids else self.raw_attribute_bank['rotation'].index_select(0, gpu_ids)
        else:
            keep_mask = np.ones(prior_n, dtype=np.bool_)
            keep_mask[deleted] = False
            surviving_rows_np = np.flatnonzero(keep_mask)
            ids = self.ids[surviving_rows_np]
            gpu_ids = self._upload(ids)
            xyz_cur = self.xyz_bank.index_select(0, gpu_ids)
            rot_cur = self.raw_attribute_bank['rotation'].index_select(0, gpu_ids)

        opened_np = motion['opened']
        opened_gpu = torch.from_numpy(opened_np).to(self.device)
        paths = self._gpu_route_paths(xyz_cur)
        owner = spatial_owner(paths, opened_gpu)

        # 1. Motion pose update (sparse region + sparse per-GS residuals).
        rt_rows, rt_vals = motion['rt_rows'], motion['rt_vals']
        rr_rows, rr_vals = motion['rr_rows'], motion['rr_vals']
        gt_rows, gt_vals = motion['gt_rows'], motion['gt_vals']
        gr_rows, gr_vals = motion['gr_rows'], motion['gr_vals']
        has_rt = len(rt_rows) > 0
        has_rr = (not motion['inherit_birth_rotation']) and (len(rr_rows) > 0)
        has_gt = len(gt_rows) > 0
        has_gr = (not motion['inherit_birth_rotation']) and (len(gr_rows) > 0)

        if has_rt:
            rt_int = torch.zeros((self._region_count, 3), dtype=torch.int32, device=self.device)
            rt_idx = torch.from_numpy(rt_rows + 1).to(self.device)
            rt_int.index_copy_(0, rt_idx, torch.from_numpy(rt_vals.astype(np.int32, copy=False)).to(self.device))
            if motion['spatial_relative']:
                rt_int = spatial_accumulate(rt_int, self._gpu_parents)
            rt_world = rt_int.float() * (motion['extent'] * motion['step_extent'])
            xyz_cur = xyz_cur + rt_world[owner]
        if has_gt:
            gt_idx = torch.from_numpy(gt_rows).to(self.device)
            gt_delta = torch.from_numpy(gt_vals.astype(np.float32, copy=False)).to(self.device) * (motion['extent'] * motion['gs_step_extent'])
            if has_rt or not dense_ids:
                xyz_cur.index_add_(0, gt_idx, gt_delta)
            else:
                xyz_cur.index_add_(0, gt_idx, gt_delta)
        if dense_ids:
            if has_rt:
                self.xyz_bank[:count].copy_(xyz_cur)
        else:
            self.xyz_bank.index_copy_(0, gpu_ids, xyz_cur)

        if has_rr or has_gr:
            if has_rr:
                rr_int = torch.zeros((self._region_count, 3), dtype=torch.int32, device=self.device)
                rr_idx = torch.from_numpy(rr_rows + 1).to(self.device)
                rr_int.index_copy_(0, rr_idx, torch.from_numpy(rr_vals.astype(np.int32, copy=False)).to(self.device))
                if motion['spatial_relative']:
                    rr_int = spatial_accumulate(rr_int, self._gpu_parents)
                rr_world = rr_int.float() * motion['step_rotation']
                rotvec = rr_world[owner]
                if has_gr:
                    gr_idx = torch.from_numpy(gr_rows).to(self.device)
                    gr_delta = torch.from_numpy(gr_vals.astype(np.float32, copy=False)).to(self.device) * motion['gs_step_rotation']
                    rotvec.index_add_(0, gr_idx, gr_delta)
                new_rot = quaternion_multiply(rotation_vector_quaternion(rotvec), rot_cur)
                if dense_ids:
                    self.raw_attribute_bank['rotation'][:count].copy_(new_rot)
                    self.attribute_bank['rotation'][:count].copy_(F.normalize(new_rot, dim=-1))
                else:
                    self.raw_attribute_bank['rotation'].index_copy_(0, gpu_ids, new_rot)
                    self.attribute_bank['rotation'].index_copy_(0, gpu_ids, F.normalize(new_rot, dim=-1))
            else:
                # Only sparse point rotations changed: touch only gr_rows!
                gr_idx = torch.from_numpy(gr_rows).to(self.device)
                target_ids = gr_idx if dense_ids else gpu_ids.index_select(0, gr_idx)
                rotvec = torch.from_numpy(gr_vals.astype(np.float32, copy=False)).to(self.device) * motion['gs_step_rotation']
                base_q = self.raw_attribute_bank['rotation'].index_select(0, target_ids)
                new_q = quaternion_multiply(rotation_vector_quaternion(rotvec), base_q)
                self.raw_attribute_bank['rotation'].index_copy_(0, target_ids, new_q)
                self.attribute_bank['rotation'].index_copy_(0, target_ids, F.normalize(new_q, dim=-1))

        # 2. Sparse opacity update (before_births or after_births, same when birth_count == 0).
        opacity_name = manifest.get('opacity_update')
        opacity_timing = manifest.get('opacity_update_timing', 'after_births')
        def apply_opacity():
            if opacity_name is None:
                return
            mode, step, rows_np, vals_np = parse_opacity_packet_sparse(
                (directory / opacity_name).read_bytes(), frame, count)
            if not len(rows_np):
                return
            rows_gpu = torch.from_numpy(rows_np).to(self.device)
            target_ids = rows_gpu if dense_ids else gpu_ids.index_select(0, rows_gpu)
            selected = self.raw_attribute_bank['opacity'].index_select(0, target_ids)
            symbols = torch.from_numpy(vals_np.astype(np.float32, copy=False)).to(self.device).reshape(-1, 1)
            updated = self._gpu_alpha_update(selected, symbols, step, mode)
            self.raw_attribute_bank['opacity'].index_copy_(0, target_ids, updated)
            self.attribute_bank['opacity'].index_copy_(0, target_ids, updated.sigmoid())

        if opacity_timing == 'before_births':
            apply_opacity()

        # 3. Sparse per-GS full attributes (FUA3): update & activate only changed rows.
        full_name = manifest.get('full_attribute_update')
        if full_name is not None:
            steps, parsed_fields = parse_full_attribute_packet_sparse(
                (directory / full_name).read_bytes(), frame, count, self.rest)
            for (name, step), (active, indices, values) in zip(zip(FIELDS, steps), parsed_fields):
                if not active:
                    continue
                rows_gpu = torch.from_numpy(indices).to(self.device)
                target_ids = rows_gpu if dense_ids else gpu_ids.index_select(0, rows_gpu)
                bank = self.raw_attribute_bank[name]
                selected = bank.index_select(0, target_ids)
                integer = torch.from_numpy(values.reshape((active, *bank.shape[1:])).astype(np.float32, copy=False)).to(self.device)
                updated = torch.where(integer.ne(0), selected + integer * step, selected)
                bank.index_copy_(0, target_ids, updated)
                if name == 'logscale':
                    self.attribute_bank['scaling'].index_copy_(0, target_ids, updated.exp())
                elif name == 'sh_dc':
                    self.attribute_bank['features'][:, :1, :].index_copy_(0, target_ids, updated)
                elif name == 'sh_rest' and self.rest:
                    self.attribute_bank['features'][:, 1:, :].index_copy_(0, target_ids, updated)

        # 4. Regional full attributes (RFA1): branchless GPU gather/where (zero GPU->CPU sync).
        regional_name = manifest.get('regional_full_attributes')
        if regional_name is not None:
            attr_part, alpha_part = parse_regional_full_packet_sparse(
                (directory / regional_name).read_bytes(), frame, self._region_count, self.rest)
            if attr_part is not None:
                steps, parsed_fields = attr_part
                for (name, step), (active, node_indices, values) in zip(zip(FIELDS, steps), parsed_fields):
                    if not active:
                        continue
                    bank = self.raw_attribute_bank[name]
                    node_delta = torch.zeros((self._region_count, *bank.shape[1:]), dtype=bank.dtype, device=self.device)
                    node_idx = torch.from_numpy(node_indices).to(self.device)
                    node_val = torch.from_numpy(values.reshape((active, *bank.shape[1:])).astype(np.float32, copy=False)).to(self.device) * step
                    node_delta.index_copy_(0, node_idx, node_val)
                    delta = node_delta.index_select(0, owner)
                    if dense_ids:
                        selected = bank[:count]
                        updated = torch.where(delta.ne(0), selected + delta, selected)
                        selected.copy_(updated)
                        if name == 'logscale':
                            self.attribute_bank['scaling'][:count].copy_(updated.exp())
                        elif name == 'sh_dc':
                            self.attribute_bank['features'][:count, :1, :].copy_(updated)
                        elif name == 'sh_rest' and self.rest:
                            self.attribute_bank['features'][:count, 1:, :].copy_(updated)
                    else:
                        selected = bank.index_select(0, gpu_ids)
                        updated = torch.where(delta.ne(0), selected + delta, selected)
                        bank.index_copy_(0, gpu_ids, updated)
                        if name == 'logscale':
                            self.attribute_bank['scaling'].index_copy_(0, gpu_ids, updated.exp())
                        elif name == 'sh_dc':
                            self.attribute_bank['features'][:, :1, :].index_copy_(0, gpu_ids, updated)
                        elif name == 'sh_rest' and self.rest:
                            self.attribute_bank['features'][:, 1:, :].index_copy_(0, gpu_ids, updated)
            if alpha_part is not None:
                _, step, node_indices, values = alpha_part
                if len(node_indices):
                    node_delta = torch.zeros((self._region_count, 1), dtype=torch.float32, device=self.device)
                    node_idx = torch.from_numpy(node_indices).to(self.device)
                    node_val = torch.from_numpy(values.astype(np.float32, copy=False)).to(self.device).reshape(-1, 1) * step
                    node_delta.index_copy_(0, node_idx, node_val)
                    delta = node_delta.index_select(0, owner)
                    if dense_ids:
                        selected = self.raw_attribute_bank['opacity'][:count]
                        updated = torch.where(delta.ne(0), selected + delta, selected)
                        selected.copy_(updated)
                        self.attribute_bank['opacity'][:count].copy_(updated.sigmoid())
                    else:
                        selected = self.raw_attribute_bank['opacity'].index_select(0, gpu_ids)
                        updated = torch.where(delta.ne(0), selected + delta, selected)
                        self.raw_attribute_bank['opacity'].index_copy_(0, gpu_ids, updated)
                        self.attribute_bank['opacity'].index_copy_(0, gpu_ids, updated.sigmoid())

        if opacity_timing == 'after_births':
            apply_opacity()

        self.ids = ids
        self._gpu_ids = gpu_ids
        self._gpu_owner = owner
        self._gpu_paths = paths
        self._dense_ids = dense_ids
        self.frame = frame
        self.last_open = torch.from_numpy(opened_np.copy())
        self.last_sources = np.empty(0, np.int64)
        self.last_survivors = surviving_rows_np
        if not dense_ids:
            self._ensure_slots()
            output = self.slots[1 - self.slot]
            output['ids'][:count].copy_(gpu_ids)
            output['xyz'][:count].copy_(xyz_cur)
            output['owner'][:count].copy_(owner)
            output['paths'][:count].copy_(paths)
            self.slot = 1 - self.slot
            self.view = self._view()
        elif len(self.view.values['xyz']) != count:
            self.view = self._view()
        return True

    @torch.no_grad()
    def advance_frame(self, directory, frame):
        """Decode a complete frame and update the GPU renderer's GS buffers.

        By default (verify_cpu=False), supported fixed-population spatial frames
        are decoded and applied incrementally on GPU without duplicating work on
        CPU or recomputing full-scene SHA-256 digests every frame. Legacy formats
        or verify_cpu=True fall back to the full CPU+GPU reference path.
        """
        if frame != self.frame + 1:
            raise ValueError('Frames must be played in order')
        directory = Path(directory)
        manifest = json.loads((directory / f'frame_{frame:03d}.json').read_text())
        if manifest.get('frame') != frame:
            raise ValueError('Frame manifest does not match the requested frame')
        can_fast = (
            not self.verify_cpu
            and manifest.get('birth_count', 0) == 0
            and manifest.get('birth') is None
            and manifest.get('feature_dc_update') is None
            and manifest.get('logscale_update') is None
            and manifest.get('color_point_mask') is None
            and manifest.get('color_stream_version') is None
        )
        if can_fast and self._advance_gpu_fast(directory, frame, manifest):
            return self.view

        # Fallback: full CPU+GPU path for legacy packets or explicit CPU verification.
        if self._portable_state is None:
            raise RuntimeError('Legacy packet requires verify_cpu=True on GPUStream')
        self._ensure_slots()
        current_ids = self.slots[self.slot]['ids'][:len(self.ids)]
        if self._dense_ids:
            gpu_reference = {name: bank[:len(self.ids)]
                             for name, bank in self.raw_attribute_bank.items()}
            gpu_reference['xyz'] = self.xyz_bank[:len(self.ids)]
        else:
            gpu_reference = {name: bank.index_select(0, current_ids)
                             for name, bank in self.raw_attribute_bank.items()}
            gpu_reference['xyz'] = self.xyz_bank.index_select(0, current_ids)
        gpu_capture = {}
        decoded, raw = decode_frame(directory, frame, self._portable_state,
                                    self._portable_raw, attribute_device=self.device,
                                    gpu_reference=gpu_reference, gpu_capture=gpu_capture,
                                    verified_prior_digest=self.expected_digest,
                                    manifest=manifest)
        decoded_digest = decoded.digest()
        if (decoded_digest.hex() != manifest['decoded_state_sha256'] or
                reference_digest(raw) != manifest['raw_state_sha256']):
            raise ValueError('Decoded frame differs from its manifest')
        rows = decoded.survivor_rows.numpy()
        birth_count = len(decoded.xyz) - len(rows)
        if self.next_uid + birth_count > self.capacity:
            raise ValueError('Stable-ID bank capacity exceeded')
        all_survive = len(rows) == len(self.ids)
        dense_ids = self._dense_ids and all_survive
        if all_survive and not birth_count:
            ids = self.ids
            gpu_ids = current_ids
        else:
            births = np.arange(self.next_uid, self.next_uid + birth_count, dtype=np.int64)
            ids = np.concatenate((self.ids if all_survive else self.ids[rows], births))
            gpu_ids = self._upload(ids)
        output = self.slots[1 - self.slot]
        n = len(ids)
        gpu_raw = {}
        for name, bank in self.raw_attribute_bank.items():
            value = gpu_capture.get(name)
            if value is None:
                prior = (self._portable_raw[name] if all_survive else
                         self._portable_raw[name].index_select(0, decoded.survivor_rows))
                if torch.equal(raw[name][:len(rows)].view(torch.int32), prior.view(torch.int32)):
                    value = (gpu_reference[name] if all_survive else
                             gpu_reference[name].index_select(0, decoded.survivor_rows.to(self.device)))
                    if birth_count:
                        value = torch.cat((value, raw[name][len(rows):].to(self.device)))
                    elif all_survive:
                        gpu_raw[name] = value
                        continue
                else:
                    value = raw[name].to(self.device)
            elif birth_count and len(value) == len(rows):
                value = torch.cat((value, raw[name][len(rows):].to(self.device)))
            if len(value) != n:
                raise ValueError(f'GPU {name} count differs from decoded frame')
            if dense_ids:
                bank[:n].copy_(value)
            else:
                bank.index_copy_(0, gpu_ids, value)
            gpu_raw[name] = value
        activated = dict(rotation=F.normalize(gpu_raw['rotation'], dim=-1),
                         scaling=gpu_raw['logscale'].exp(), opacity=gpu_raw['opacity'].sigmoid(),
                         features=torch.cat((gpu_raw['sh_dc'], gpu_raw['sh_rest']), dim=1))
        for name, value in activated.items():
            if dense_ids:
                self.attribute_bank[name][:n].copy_(value)
            else:
                self.attribute_bank[name].index_copy_(0, gpu_ids, value)
        output['ids'][:n].copy_(gpu_ids)
        gpu_xyz = gpu_capture.get('xyz')
        output['xyz'][:n].copy_(gpu_xyz if gpu_xyz is not None else raw['xyz'])
        if dense_ids:
            self.xyz_bank[:n].copy_(output['xyz'][:n])
        else:
            self.xyz_bank.index_copy_(0, gpu_ids, output['xyz'][:n])
        output['owner'][:n].copy_(decoded.owner)
        output['paths'][:n].copy_(decoded.spatial_paths)
        self.ids, self.next_uid = ids, self.next_uid + birth_count
        self._gpu_ids = gpu_ids
        self._gpu_owner = output['owner'][:n]
        self._gpu_paths = output['paths'][:n]
        self._dense_ids = dense_ids
        self.slot, self.frame = 1 - self.slot, frame
        self.expected_digest = decoded_digest
        self.last_open = decoded.spatial_open.clone()
        self.last_sources = decoded.birth_sources.numpy().copy()
        self.last_survivors = rows.copy()
        self._portable_state, self._portable_raw = decoded, raw
        self.view = self._view()
        return self.view

    def _view(self):
        n = len(self.ids)
        if self._dense_ids:
            # Dense stable IDs are 0..n-1; expose bank slices directly without copying.
            values = dict(xyz=self.xyz_bank[:n],
                          **{name: bank[:n] for name, bank in self.attribute_bank.items()})
            return StreamView(values, self.sh_degree)
        self._ensure_slots()
        slot = self.slots[self.slot]
        ids = slot['ids'][:n]
        values = dict(xyz=slot['xyz'][:n])
        for name, bank in self.attribute_bank.items():
            values[name] = torch.index_select(bank, 0, ids, out=slot[name][:n])
        return StreamView(values, self.sh_degree)

    @torch.no_grad()
    def capture_raw(self):
        n = len(self.ids)
        if self._dense_ids:
            raw = {name: bank[:n].cpu().clone() for name, bank in self.raw_attribute_bank.items()}
            raw['xyz'] = self.xyz_bank[:n].cpu().clone()
            return {name: raw[name] for name in RAW_FIELDS}
        actual_ids = self._gpu_ids.cpu().numpy()
        if not np.array_equal(actual_ids, self.ids):
            raise ValueError('GPU survivor IDs differ from independent host mapping')
        raw = {name: bank.index_select(0, self._gpu_ids).cpu().clone()
               for name, bank in self.raw_attribute_bank.items()}
        raw['xyz'] = self.xyz_bank.index_select(0, self._gpu_ids).cpu().clone()
        return {name: raw[name] for name in RAW_FIELDS}

    @torch.no_grad()
    def capture_state(self, raw=None):
        raw = self.capture_raw() if raw is None else raw
        n = len(self.ids)
        return DecodedState(raw['xyz'], raw['rotation'], self._gpu_owner[:n].cpu().clone(),
            self.reference.parents.clone(), self.frame, torch.from_numpy(self.last_sources.copy()),
            self._gpu_paths[:n].cpu().clone(), self.last_open.clone(), self.reference.spatial_centers,
            self.reference.spatial_support_ball, self.reference.spatial_leaf_centers,
            self.reference.spatial_leaf_nodes, torch.from_numpy(self.last_survivors.copy()))

    @torch.no_grad()
    def verify_render_inputs(self, raw, *, atol=0.):
        expected=dict(xyz=raw['xyz'].to(self.device),
            rotation=F.normalize(raw['rotation'].to(self.device),dim=-1),
            scaling=raw['logscale'].to(self.device).exp(),
            opacity=raw['opacity'].to(self.device).sigmoid(),
            features=torch.cat((raw['sh_dc'].to(self.device),raw['sh_rest'].to(self.device)),1))
        errors = {}
        for name,value in expected.items():
            actual=self.view.values[name]
            error=float((actual-value).abs().max()) if value.numel() else 0.
            errors[name] = error
            if (not bool(torch.isfinite(actual).all()) or
                    (not torch.equal(actual.view(torch.int32),value.view(torch.int32)) if atol == 0 else error > atol)):
                raise ValueError(f'GPU activated {name} differs from the canonical renderer input: {error}')
        return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stream_dir', type=Path)
    parser.add_argument('--reference', type=Path,
                        help='Reference NPZ; defaults to the first reference in stream_dir')
    parser.add_argument('--through', type=int,
                        help='Last frame to decode; defaults to the last motion file')
    parser.add_argument('--save-npz', type=Path,
                        help='Optionally write decoded raw GS attributes')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda',
                        help='Use GPU playback by default; cpu selects the reference decoder')
    parser.add_argument('--verify-gpu', action='store_true',
                        help='Compare each GPU state to the CPU reference (copies data back)')
    args = parser.parse_args()
    directory = args.stream_dir
    references = sorted(directory.glob('reference_frame*.npz'))
    reference = args.reference or (references[0] if references else None)
    if reference is None:
        parser.error('No decoder reference found')
    motions = sorted(directory.glob('motion_*.bin'))
    if args.through is None and not motions:
        parser.error('No motion frames found; pass --through for reference only')
    through = args.through if args.through is not None else int(motions[-1].stem[-3:])
    if args.device == 'cpu':
        if args.verify_gpu:
            parser.error('--verify-gpu requires --device cuda')
        state, raw = replay(directory, reference, through)
    else:
        with np.load(reference, allow_pickle=False) as archive:
            raw = {name: torch.from_numpy(archive[name].copy()) for name in RAW_FIELDS}
            state = DecodedState.from_reference(archive)
        if through < state.frame_index:
            parser.error('Requested frame precedes the decoder reference')
        capacity = len(state.xyz)
        for frame in range(state.frame_index + 1, through + 1):
            manifest = json.loads((directory / f'frame_{frame:03d}.json').read_text())
            capacity += int(manifest['birth_count'])
        player = GPUStream(state, raw, capacity=capacity, verify_cpu=args.verify_gpu)
        for frame in range(state.frame_index + 1, through + 1):
            player.advance_frame(directory, frame)
            if args.verify_gpu:
                actual = player.capture_raw()
                for name in RAW_FIELDS:
                    error = float((actual[name] - player._portable_raw[name]).abs().max()) if actual[name].numel() else 0.
                    if not bool(torch.isfinite(actual[name]).all()) or error > 1e-5:
                        raise ValueError(f'GPU {name} differs from CPU reference at frame {frame}: {error}')
        raw = player.capture_raw()
        state = player.capture_state(raw)
    if args.save_npz:
        args.save_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_npz,
            **{name: value.cpu().numpy() for name, value in raw.items()})
    if args.device == 'cuda':
        suffix = f' cpu_reference_sha256={player._portable_state.digest().hex()}' if args.verify_gpu else ''
        print(f'frame={state.frame_index} gs={len(state.xyz)} gpu_state_sha256={state.digest().hex()}{suffix}')
    else:
        print(f'frame={state.frame_index} gs={len(state.xyz)} decoder_sha256={state.digest().hex()}')


if __name__ == '__main__':
    main()
