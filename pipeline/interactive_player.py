"""Read-only sequence loading, bounded RAM caching and free-view rendering.

The desktop UI lives in scripts/interactive_player.py. This module uses the
existing packet decoder and installed renderer; it never writes to a run.
"""

from collections import OrderedDict, deque
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
import re
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F
from omegaconf import OmegaConf

from libgs.data.types import TensorSpace
from libgs.data.utils.graphics import getProjectionMatrix
from libgs.renderer import Renderer, RendererConfig

from pipeline.model.frame_stream_decode import decode_frame
from pipeline.model.frame_stream_format import DecodedState, RAW_FIELDS, reference_digest, _validate_state


@dataclass
class CameraPreset:
    name: str
    width: int
    height: int
    world_view: np.ndarray
    fovx: float
    fovy: float
    nd_cx: float | None = None
    nd_cy: float | None = None
    znear: float = .01
    zfar: float = 100.


def resolve_run(path):
    path = Path(path).expanduser().resolve()
    if path.name == 'rigid_tree' and path.parent.name == 'frame_storage':
        path = path.parent.parent
    if not (path / 'config.yaml').is_file():
        candidates = sorted(p.parent for p in path.glob('*/config.yaml'))
        if len(candidates) == 1:
            path = candidates[0]
        else:
            raise ValueError(f'Choose an experiment directory containing config.yaml: {path}')
    stream = path / 'frame_storage' / 'rigid_tree'
    if not (stream / 'reference_frame0.npz').is_file():
        raise ValueError(f'No frame-0 reference stream in {stream}')
    return path, stream


def _load_cameras(run, config):
    """Read exact dataset intrinsics when available, without opening images."""
    warnings = []
    presets = {}
    data_root = Path(str(config.data.root)).expanduser()
    if not data_root.is_absolute():
        data_root = Path(__file__).resolve().parents[1] / data_root
    if data_root.exists():
        from libgs.utils.config import to_structured
        from pipeline.data import DataConfig, DataModule
        data_config, extra = to_structured(config.data, DataConfig)
        if extra:
            raise ValueError(f'Unknown data configuration: {extra}')
        data_config.root = str(data_root)
        data_config.shuffle = False
        data = DataModule(data_config)
        data.setup()
        for dataset in (data.scene.test_dataset, data.scene.train_dataset):
            if dataset is None:
                continue
            for item in dataset.items:
                name = item.path.stem
                if name in presets:
                    continue
                width, height = dataset.resolve_size(item)
                presets[name] = CameraPreset(name, width, height,
                    item.get_world2view2().numpy().copy(), item.fovx, item.fovy,
                    None if item.cx is None else item.cx / item.width,
                    None if item.cy is None else item.cy / item.height,
                    item.znear, item.zfar)
    else:
        warnings.append('Dataset unavailable: camera presets use saved metadata and centered principal points.')
        for row in json.loads((run / 'cameras.json').read_text()):
            name = row.get('img_name', f"camera{row.get('id', 0):02d}")
            if name in presets:
                continue
            c2w = np.eye(4)
            c2w[:3, :3] = row['rotation']
            c2w[:3, 3] = row['position']
            width, height = int(row['width']), int(row['height'])
            presets[name] = CameraPreset(name, width, height,
                np.linalg.inv(c2w).T.astype(np.float32),
                2 * math.atan(width / (2 * row['fx'])),
                2 * math.atan(height / (2 * row['fy'])))
    if not presets:
        raise ValueError('No camera presets found')
    return dict(sorted(presets.items())), warnings


class OrbitCamera:
    """COLMAP/OpenCV camera axes: right, down, forward."""
    def __init__(self, preset, xyz):
        self.xyz_sample = xyz[::max(1, len(xyz) // 10000)].numpy()
        self.reset(preset)

    def reset(self, preset):
        self.preset = preset
        c2w = np.linalg.inv(preset.world_view.T.astype(np.float64))
        self.rotation = c2w[:3, :3]
        position = c2w[:3, 3]
        depths = (self.xyz_sample - position) @ self.rotation[:, 2]
        positive = depths[depths > 0]
        self.radius = max(.01, float(np.median(positive))) if len(positive) else 1.
        self.target = position + self.rotation[:, 2] * self.radius
        self.world_up = -self.rotation[:, 1].copy()
        self.fovy = preset.fovy
        self.unchanged_pose = True

    @staticmethod
    def _rotation(axis, angle):
        axis = axis / np.linalg.norm(axis)
        x, y, z = axis
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return np.eye(3) + math.sin(angle) * skew + (1-math.cos(angle)) * (skew @ skew)

    def orbit(self, dx, dy):
        yaw = self._rotation(self.world_up, -dx * .004)
        pitch = self._rotation(self.rotation[:, 0], -dy * .004)
        self.rotation = yaw @ pitch @ self.rotation
        self.unchanged_pose = False

    def pan(self, dx, dy, viewport_height):
        scale = 2 * self.radius * math.tan(self.fovy / 2) / max(viewport_height, 1)
        self.target -= scale * (dx * self.rotation[:, 0] + dy * self.rotation[:, 1])
        self.unchanged_pose = False

    def zoom(self, steps):
        self.radius = float(np.clip(self.radius * math.exp(-steps * .12), 1e-5, 1e5))
        self.unchanged_pose = False

    def move(self, right, up, forward):
        self.target += .04 * self.radius * (
            right * self.rotation[:, 0] - up * self.rotation[:, 1] + forward * self.rotation[:, 2])
        self.unchanged_pose = False

    def viewpoint(self, width, height, device):
        preset = self.preset
        if self.unchanged_pose:
            world_view = torch.as_tensor(preset.world_view, device=device)
        else:
            c2w = np.eye(4)
            c2w[:3, :3] = self.rotation
            c2w[:3, 3] = self.target - self.rotation[:, 2] * self.radius
            world_view = torch.as_tensor(np.linalg.inv(c2w).T.astype(np.float32), device=device)
        ratio = math.tan(preset.fovx / 2) / math.tan(preset.fovy / 2)
        fovx = preset.fovx if self.fovy == preset.fovy else 2 * math.atan(math.tan(self.fovy / 2) * ratio)
        projection = getProjectionMatrix(preset.znear, preset.zfar, fovx, self.fovy,
                                          preset.nd_cx, preset.nd_cy).T.to(device)
        return TensorSpace(
            # Renderer reads only the shape; an expanded scalar avoids allocating an image.
            image=torch.empty(1).expand(3, height, width),
            fovx=fovx, fovy=self.fovy, world_view_transform=world_view,
            full_proj_transform=world_view @ projection,
            camera_center=world_view.inverse()[3, :3])


@dataclass
class CachedFrame:
    raw: dict
    state: DecodedState | None
    size: int


def _memory_bytes(raw, state=None):
    tensors = list(raw.values())
    if state is not None:
        tensors += [getattr(state, field.name) for field in fields(state)
                    if torch.is_tensor(getattr(state, field.name))]
    storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
                for tensor in tensors}
    return sum(storages.values())


class CachedSequence:
    """Decode unchanged packets, cache exact float32 attributes, and seek safely.

    Every 30th cached frame also retains its canonical decoder state. Backward
    seeks can restart there, while ordinary cached frames are ready to upload.
    The frame-0 reference is always retained. No decoded frames are written out.
    """
    def __init__(self, run, cache_mb=6144):
        self.run, self.directory = resolve_run(run)
        self.config = OmegaConf.load(self.run / 'config.yaml')
        with np.load(self.directory / 'reference_frame0.npz', allow_pickle=False) as archive:
            state = DecodedState.from_reference(archive)
            raw = {name: torch.from_numpy(archive[name].copy()) for name in RAW_FIELDS}
        _validate_state(state)
        if state.frame_index != 0:
            raise ValueError('Expected a frame-0 reference')
        self.manifests = {}
        for path in self.directory.glob('frame_*.json'):
            match = re.fullmatch(r'frame_(\d+)', path.stem)
            if match:
                index = int(match[1])
                if index > 0:
                    self.manifests[index] = json.loads(path.read_text())
        self.last_frame = max(self.manifests, default=0)
        missing = set(range(1, self.last_frame + 1)) - self.manifests.keys()
        if missing:
            raise ValueError(f'Missing stream frames: {sorted(missing)[:8]}')
        self.cache_limit = int(cache_mb * 1024**2)
        self._test_psnr = {}
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.frame = 0
        self.decode_state, self.decode_raw = state, raw
        self.decode_digest = state.digest()
        self._store(0, raw, state)
        self.presets, self.warnings = _load_cameras(self.run, self.config)
        self.estimated_full_cache_mb = (
            sum(value.numel() * value.element_size() for value in raw.values()) *
            (self.last_frame + 1) * 1.1 / 1024**2)

    def test_psnr(self, frame):
        """Saved held-out metric for this frame, independent of the free camera."""
        if frame not in self._test_psnr:
            path = self.run / 'frame_summary' / f'frame_{frame:03d}.json'
            value = None
            if path.is_file():
                summary = json.loads(path.read_text())
                value = summary.get('evaluation', {}).get('test', {}).get('psnr')
            self._test_psnr[frame] = (
                float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) else None)
        return self._test_psnr[frame]

    def _store(self, frame, raw, state=None):
        old = self.cache.pop(frame, None)
        if old is not None:
            self.cache_bytes -= old.size
        if frame % 30 != 0:
            state = None
        entry = CachedFrame(raw, state, _memory_bytes(raw, state))
        if frame == 0 and entry.size > self.cache_limit:
            raise ValueError('Cache limit is smaller than the frame-0 reference; increase --cache-mb')
        if frame and entry.size + self.cache[0].size > self.cache_limit:
            return  # Decoder state can still advance when one large frame does not fit in the cache.
        self.cache[frame] = entry
        self.cache_bytes += entry.size
        self._trim(protected=(frame,))

    def _trim(self, protected=()):
        while self.cache_bytes > self.cache_limit and len(self.cache) > 1:
            ordinary = [key for key, value in self.cache.items()
                        if key != 0 and key not in protected and value.state is None]
            candidates = ordinary or [key for key in self.cache if key != 0 and key not in protected]
            if not candidates:
                break
            self.cache_bytes -= self.cache.pop(candidates[0]).size

    def set_cache_limit(self, megabytes):
        limit = int(megabytes) * 1024**2
        if limit < self.cache[0].size:
            raise ValueError('Cache limit is smaller than the frame-0 reference')
        self.cache_limit = limit
        self._trim()

    @torch.no_grad()
    def seek(self, target, *, cancelled=lambda: False, progress=lambda *_: None):
        if not 0 <= target <= self.last_frame:
            raise ValueError(f'Frame must be between 0 and {self.last_frame}')
        if target in self.cache:
            self.cache.move_to_end(target)
            self.frame = target
            return self.cache[target].raw
        bases = {frame: (entry.state, entry.raw) for frame, entry in self.cache.items()
                 if frame <= target and entry.state is not None}
        if self.decode_state.frame_index <= target:
            bases[self.decode_state.frame_index] = (self.decode_state, self.decode_raw)
        base = max(bases)
        state, raw = bases[base]
        digest = self.decode_digest if state is self.decode_state else state.digest()
        for frame in range(base + 1, target + 1):
            if cancelled():
                return None
            manifest = self.manifests[frame]
            decoded, current = decode_frame(self.directory, frame, state, raw,
                verified_prior_digest=digest, manifest=manifest)
            digest = decoded.digest()
            if (digest.hex() != manifest['decoded_state_sha256'] or
                    reference_digest(current) != manifest['raw_state_sha256']):
                raise ValueError(f'Decoded frame {frame} differs from its manifest')
            state, raw = decoded, current
            self.decode_state, self.decode_raw, self.decode_digest = state, raw, digest
            self._store(frame, raw, state)
            progress(frame, target)
        self.frame = target
        return raw


class _ActivatedView:
    def __init__(self, raw):
        self.active_sh_degree = self.max_sh_degree = math.isqrt(1 + raw['sh_rest'].shape[1]) - 1
        self.values = dict(xyz=raw['xyz'], rotation=F.normalize(raw['rotation'], dim=-1),
            scaling=raw['logscale'].exp(), opacity=raw['opacity'].sigmoid(),
            features=torch.cat((raw['sh_dc'], raw['sh_rest']), dim=1))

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


class SequenceRenderer:
    def __init__(self, sequence, camera_name='cam00'):
        if not torch.cuda.is_available():
            raise RuntimeError('The interactive player requires CUDA in the ReConGS environment')
        self.sequence = sequence
        self.device = torch.device('cuda')
        # The installed native backend performs covariance and SH conversion.
        self.renderer = Renderer(RendererConfig(), None).eval()
        self.background = torch.full((3,), float(sequence.config.data.white_background), device=self.device)
        self.loaded_frame = None
        self.upload_ms = 0.
        self.warmed_shapes = set()
        self._rgba_buffer = None
        raw = sequence.cache[0].raw
        preset = sequence.presets.get(camera_name, next(iter(sequence.presets.values())))
        self.camera = OrbitCamera(preset, raw['xyz'])

    @torch.no_grad()
    def set_frame(self, frame, raw):
        if self.loaded_frame == frame:
            return
        start = time.perf_counter()
        gpu_raw = {name: value.to(self.device, non_blocking=True) for name, value in raw.items()}
        self.renderer.gaussians = _ActivatedView(gpu_raw)
        torch.cuda.synchronize()
        self.upload_ms = (time.perf_counter() - start) * 1000
        self.loaded_frame = frame

    @torch.no_grad()
    def render(self, max_width=1000, scale=1.):
        preset = self.camera.preset
        width = max(64, round(min(preset.width, max_width) * scale))
        height = max(48, round(width * preset.height / preset.width))
        viewpoint = self.camera.viewpoint(width, height, self.device)
        if (width, height) not in self.warmed_shapes:
            for _ in range(3):
                self.renderer(viewpoint, self.background)['render'].clamp(0, 1)
            self.warmed_shapes.add((width, height))
            torch.cuda.synchronize()
        start = time.perf_counter()
        image = self.renderer(viewpoint, self.background)['render'].clamp(0, 1)
        torch.cuda.synchronize()
        render_ms = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        rgb = image.permute(1, 2, 0).contiguous().cpu().numpy()
        if self._rgba_buffer is None or self._rgba_buffer.shape != (height, width, 4):
            self._rgba_buffer = np.ones((height, width, 4), dtype=np.float32)
        rgba = self._rgba_buffer
        rgba[:, :, :3] = rgb
        return rgba, dict(render_ms=render_ms, render_fps=1000/max(render_ms, 1e-6),
            upload_ms=self.upload_ms, readback_ms=(time.perf_counter()-start)*1000,
            points=len(self.renderer.gaussians.get_xyz), width=width, height=height)


class PlayerWorker:
    """Own CUDA on one worker thread so decoding never blocks the desktop UI."""
    def __init__(self, run, *, cache_mb=6144, width=1000, fps=30., camera='cam00', frame=0,
                 capture_dir='tmp/player_captures'):
        self.cache_mb, self.width, self.fps = cache_mb, width, fps
        self.initial_camera, self.initial_frame = camera, frame
        self.capture_dir = Path(capture_dir).expanduser()
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stopping = threading.Event()
        self.commands = deque()
        self.revision = 0
        self.image = None
        self.state = dict(ready=False, status='Loading experiment...', playing=False,
                          frame=0, last_frame=0, progress=0., error='', cache_count=0)
        self.thread = threading.Thread(target=self._run, args=(str(run),), daemon=True,
                                       name='my4dgs-player')

    def start(self):
        self.thread.start()

    def post(self, kind, value=None):
        with self.lock:
            if kind in ('seek', 'load'):
                self.revision += 1
            self.commands.append((kind, value, self.revision))
        self.wake.set()

    def snapshot(self):
        with self.lock:
            state, image = self.state.copy(), self.image
            self.image = None
        return state, image

    def close(self):
        self.stopping.set()
        self.wake.set()
        self.thread.join(timeout=5)

    def _publish(self, **kwargs):
        with self.lock:
            self.state.update(kwargs)

    def _cancelled(self, revision):
        return self.stopping.is_set() or revision != self.revision

    def _load(self, run):
        self._publish(status='Loading experiment...', error='', playing=False)
        sequence = CachedSequence(run, self.cache_mb)
        renderer = SequenceRenderer(sequence, self.initial_camera)
        self.sequence, self.renderer = sequence, renderer
        self.current_frame = 0
        self.playing, self.loop = False, True
        self.preload_next = None
        self.scale = 1.
        self.render_times = deque(maxlen=30)
        self.last_image = None
        self.dirty = True
        self.next_frame_time = time.perf_counter()
        self._publish(ready=True, run=str(sequence.run), cameras=list(sequence.presets),
            camera=renderer.camera.preset.name, frame=0, last_frame=sequence.last_frame,
            progress=0., playing=False, loop=True, fov=math.degrees(renderer.camera.fovy),
            native_width=renderer.camera.preset.width, native_height=renderer.camera.preset.height,
            estimated_cache_mb=sequence.estimated_full_cache_mb,
            warning=' '.join(sequence.warnings), status='Ready')
        self._seek(min(self.initial_frame, sequence.last_frame), self.revision)

    def _seek(self, target, revision):
        target = max(0, min(int(target), self.sequence.last_frame))
        start = time.perf_counter()
        def progress(frame, destination):
            self._publish(status=f'Decoding frame {frame} / {destination}',
                          progress=frame / max(1, destination))
        raw = self.sequence.seek(target, cancelled=lambda: self._cancelled(revision), progress=progress)
        if raw is None or self._cancelled(revision):
            return
        self.renderer.set_frame(target, raw)
        self.current_frame = target
        self.dirty = True
        self._publish(frame=target, decode_ms=(time.perf_counter()-start)*1000,
                      progress=0., status='Playing' if self.playing else 'Paused')

    def _command(self, kind, value, revision):
        if kind == 'load':
            if revision == self.revision:
                self._load(value)
            return
        if not hasattr(self, 'sequence'):
            return
        camera = self.renderer.camera
        if kind == 'seek':
            if revision != self.revision:
                return
            self.playing = False
            self.preload_next = None
            self._seek(value, revision)
        elif kind == 'playing':
            self.playing = bool(value)
            self.preload_next = None
            self.next_frame_time = time.perf_counter()
            self._publish(status='Playing' if self.playing else 'Paused', error='', progress=0.)
        elif kind == 'loop':
            self.loop = bool(value)
            self._publish(loop=self.loop)
        elif kind == 'fps':
            self.fps = float(value)
        elif kind == 'camera':
            camera.reset(self.sequence.presets[value])
            self.render_times.clear()
            self._publish(camera=value, fov=math.degrees(camera.fovy),
                          native_width=camera.preset.width, native_height=camera.preset.height)
        elif kind == 'reset':
            camera.reset(camera.preset)
            self._publish(fov=math.degrees(camera.fovy))
        elif kind == 'orbit':
            camera.orbit(*value)
        elif kind == 'pan':
            camera.pan(*value)
        elif kind == 'zoom':
            camera.zoom(value)
        elif kind == 'move':
            camera.move(*value)
        elif kind == 'fov':
            camera.fovy = math.radians(value)
            self._publish(fov=value)
        elif kind == 'scale':
            self.scale = float(value)
            self.render_times.clear()
        elif kind == 'cache_mb':
            cache_mb = max(64, int(value))
            self.sequence.set_cache_limit(cache_mb)
            self.cache_mb = cache_mb
        elif kind == 'preload':
            if self.preload_next is not None:
                self.preload_next = None
                self._publish(status='Predecode stopped', progress=0.)
            elif self.sequence.estimated_full_cache_mb > self.cache_mb:
                raise ValueError(f'Predecode needs about {self.sequence.estimated_full_cache_mb:.0f} MB RAM. '
                                 'Increase Cache limit (MB), then try again.')
            else:
                self.playing = False
                self.preload_next = 0
                self._publish(error='')
        elif kind == 'capture':
            if self.last_image is None:
                return
            from datetime import datetime
            from PIL import Image
            destination = self.capture_dir.resolve()
            outputs = Path(__file__).resolve().parents[1] / 'output'
            if destination.is_relative_to(self.sequence.run) or destination.is_relative_to(outputs.resolve()):
                raise ValueError('Save captures outside historical output directories, for example tmp/player_captures')
            destination.mkdir(parents=True, exist_ok=True)
            name = f'{self.sequence.run.name}_frame{self.current_frame:03d}_{datetime.now():%Y%m%d_%H%M%S_%f}.png'
            path = destination / name
            Image.fromarray(np.rint(self.last_image[:, :, :3]*255).astype(np.uint8)).save(path)
            self._publish(status=f'Saved {path}', last_capture=str(path))
        self.dirty |= kind in ('camera', 'reset', 'orbit', 'pan', 'zoom', 'move', 'fov', 'scale')
        self._publish(playing=self.playing)

    def _render(self):
        image, stats = self.renderer.render(self.width, self.scale)
        stats['test_psnr'] = self.sequence.test_psnr(self.current_frame)
        self.render_times.append(stats['render_ms'])
        stats['render_ms'] = sum(self.render_times) / len(self.render_times)
        stats['render_fps'] = 1000 / max(stats['render_ms'], 1e-6)
        self.last_image = image
        with self.lock:
            self.image = image
            self.state.update(stats)
        self.dirty = False

    @torch.no_grad()
    def _run(self, run):
        try:
            self._load(run)
        except Exception as error:
            self._publish(status='Could not load experiment', error=str(error))
        while not self.stopping.is_set():
            try:
                with self.lock:
                    commands = list(self.commands)
                    self.commands.clear()
                for command in commands:
                    self._command(*command)
                if not hasattr(self, 'sequence'):
                    self.wake.wait(.05)
                    self.wake.clear()
                    continue
                now = time.perf_counter()
                if self.playing and now >= self.next_frame_time:
                    target = self.current_frame + 1
                    if target > self.sequence.last_frame:
                        if self.loop:
                            target = 0
                        else:
                            self.playing = False
                            self._publish(playing=False, status='End of sequence')
                    if self.playing:
                        self._seek(target, self.revision)
                        # Preserve every temporal frame; slow decoding slows playback.
                        self.next_frame_time = max(now + 1/self.fps, time.perf_counter())
                if self.dirty:
                    self._render()
                if self.preload_next is not None:
                    frame = self.preload_next
                    raw = self.sequence.seek(frame, cancelled=lambda: self.stopping.is_set() or bool(self.commands))
                    if raw is not None:
                        self.preload_next += 1
                    self._publish(status=f'Predecoding {frame + 1} / {self.sequence.last_frame + 1}',
                                  progress=(frame + 1)/(self.sequence.last_frame + 1))
                    if self.preload_next > self.sequence.last_frame:
                        self.preload_next = None
                        self._publish(status=f'Ready: {len(self.sequence.cache)} frames cached', progress=0.)
                self._publish(cache_count=len(self.sequence.cache),
                              cache_used_mb=self.sequence.cache_bytes/1024**2, cache_limit_mb=self.cache_mb)
                self.wake.wait(.002 if (self.playing or self.preload_next is not None) else .025)
                self.wake.clear()
            except Exception as error:
                self.playing = False
                self.preload_next = None
                self.dirty = False
                self._publish(playing=False, error=str(error), status='Operation failed', progress=0.)
