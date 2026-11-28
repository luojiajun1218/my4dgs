#!/usr/bin/env python3
"""Render real adaptive GS ownership levels from historical decoded frames.

The original RGB image and a 3-channel contribution-weight raster are rendered
using identical geometry, opacity and camera. Per visible pixel, the level
group with the largest cumulative alpha contribution selects the overlay hue.
This displays groups of depths, not individual region boundaries.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from libgs.renderer import Renderer
from pipeline.data import DataModule
from pipeline.model.frame_stream_decode import replay
from scripts.evaluate_frame_views import _load_config, _make_model
from scripts.analyze_stop_split_counterfactual import node_depths

# Sampled from the live Feishu method whiteboard: large/medium/local.
PALETTE = np.array([[121, 206, 79], [250, 185, 31], [208, 96, 230]], dtype=np.uint8)


@torch.no_grad()
def render(scene, frame, output):
    run = ROOT / 'output/baseline' / scene
    stream = run / 'frame_storage/rigid_tree'
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the native GS rasterizer')
    config = _load_config(run / 'config.yaml', None)
    config.data.shuffle = False
    state, raw = replay(stream, stream / 'reference_frame0.npz', frame)
    manifest = json.loads((stream / f'frame_{frame:03d}.json').read_text())
    summary = json.loads((run / 'frame_summary' / f'frame_{frame:03d}.json').read_text())
    if state.frame_index != frame or state.digest().hex() != manifest['decoded_state_sha256']:
        raise ValueError('Decoded state does not match the requested frame')
    owner = state.owner.numpy()
    levels = node_depths(state.parents.numpy())[owner].astype(np.int64)
    if levels.min() < 1 or levels.max() > 5:
        raise ValueError('Unexpected adaptive frontier level')
    recorded = {int(x['node']): int(x['count']) for x in summary['flat_region_diagnostics']['regions']}
    ids, counts = np.unique(owner, return_counts=True)
    if len(ids) != len(recorded) or any(recorded.get(int(n)) != int(c) for n, c in zip(ids, counts)):
        raise ValueError('Decoded owners disagree with frame diagnostics')

    data = DataModule(config.data)
    data.setup()
    data.current_frame = frame
    dataset = data.get_test_dataset()
    choices = [i for i, item in enumerate(dataset.items) if Path(str(item.path)).name == 'cam00.png']
    if len(choices) != 1:
        raise ValueError(f'Expected one held-out cam00, found {len(choices)}')
    view = dataset[choices[0]].to('cuda')
    model = _make_model(raw, config.module.sh_degree, 'cuda')
    renderer = Renderer(config.module.renderer, model)
    background = torch.full((3,), 1. if config.data.white_background else 0., device='cuda')
    rgb = renderer(view, background)['render'].clamp(0, 1)

    group = np.where(levels <= 2, 0, np.where(levels == 3, 1, 2))
    onehot = torch.nn.functional.one_hot(torch.from_numpy(group).to('cuda'), num_classes=3).float()
    # Black background ensures the three channels sum to the accumulated alpha.
    weights = renderer(view, torch.zeros(3, device='cuda'), override_color=onehot)['render'].clamp(0, 1)
    rgb = rgb.permute(1, 2, 0).cpu().numpy()
    weights = weights.permute(1, 2, 0).cpu().numpy()
    alpha = np.clip(weights.sum(axis=-1), 0, 1)
    dominant = np.argmax(weights, axis=-1).astype(np.uint8)
    visible = alpha >= 0.1
    confidence = np.divide(weights.max(axis=-1), alpha, out=np.zeros_like(alpha), where=alpha > 1e-8)
    overlay_color = PALETTE[dominant].astype(np.float32) / 255
    overlay = rgb.copy()
    # Preserve scene context; mixed/transparent pixels are colorized less strongly.
    opacity = np.where(visible, 0.62, 0).astype(np.float32)[..., None]
    overlay = rgb * (1 - opacity) + overlay_color * opacity
    categorical = PALETTE[dominant].copy()
    categorical[~visible] = (242, 242, 242)
    stem = f'{scene}_frame{frame:03d}_cam00'
    Image.fromarray(np.uint8(np.round(rgb * 255))).save(output / f'{stem}_rgb.png')
    Image.fromarray(np.uint8(np.round(np.clip(overlay, 0, 1) * 255))).save(output / f'{stem}_overlay.png')
    Image.fromarray(categorical).save(output / f'{stem}_classes.png')
    np.savez_compressed(output / f'{stem}_weights.npz', class_weights=weights.astype(np.float16),
                        total_alpha=alpha.astype(np.float16), dominant_group=dominant, visible=visible)
    report = dict(scene=scene, frame=frame, camera='cam00', source=str(run),
                  decoded_state_sha256=state.digest().hex(),
                  palette_rgb=PALETTE.tolist(), groups=['depth 1-2', 'depth 3', 'depth 4-5'],
                  assignment='largest per-pixel accumulated alpha contribution among level groups',
                  alpha_threshold=0.1, overlay_opacity=0.62,
                  source_gaussians_by_depth=[int(np.count_nonzero(levels == d)) for d in range(1, 6)],
                  dominant_visible_pixels_by_group=[int(np.count_nonzero(visible & (dominant == j))) for j in range(3)],
                  visible_pixels=int(visible.sum()), mixed_pixels_below_0_75_confidence=int(np.count_nonzero(visible & (confidence < 0.75))),
                  note='Final owner depths use previous-frame routed positions; visualization shows visible pixel contributions, not region boundaries or pixel-area statistics.')
    (output / f'{stem}_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', required=True, choices=('coffee_martini', 'cook_spinach', 'cut_roasted_beef', 'flame_salmon', 'flame_steak', 'sear_steak'))
    p.add_argument('--frame', type=int, required=True, choices=range(1, 300))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    render(args.scene, args.frame, args.output)


if __name__ == '__main__':
    main()
