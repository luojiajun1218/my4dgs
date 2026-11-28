"""Audit and record one completed Meeting Rooms depth-ablation sequence."""

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import sys

from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.model.frame_stream_decode import replay

PACKETS = ('motion', 'birth', 'opacity_update', 'feature_dc_update',
           'logscale_update', 'full_attribute_update',
           'regional_full_attributes', 'color_point_mask')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, choices=('discussion', 'trimming', 'vrheadset'))
    parser.add_argument('--depth', required=True, type=int, choices=range(6))
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--baseline', required=True, type=Path)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    experiment = Path(cfg.output_dir) / cfg.experiment_name
    launch = json.loads((experiment / 'launch_manifest.json').read_text())
    runs = [p for p in experiment.iterdir() if p.is_dir() and (p / 'frame_summary').is_dir()]
    if len(runs) != 1 or launch['scene'] != args.scene:
        raise ValueError('Expected one run for the selected scene')
    run = runs[0]
    stream = run / 'frame_storage/rigid_tree'
    reference = stream / 'reference_frame0.npz'
    baseline_reference = args.baseline / 'frame_storage/rigid_tree/reference_frame0.npz'
    if digest(reference) != digest(baseline_reference):
        raise ValueError('Shared initial reference differs from the baseline')
    summaries = sorted((run / 'frame_summary').glob('frame_*.json'))
    if [p.name for p in summaries] != [f'frame_{i:03d}.json' for i in range(1, 300)]:
        raise ValueError('The sequence must have exactly dynamic frames 1–299')
    rows = []
    for frame, path in enumerate(summaries, 1):
        row = json.loads(path.read_text())
        base = json.loads((args.baseline / 'frame_summary' / path.name).read_text())
        manifest_path = stream / f'frame_{frame:03d}.json'
        manifest = json.loads(manifest_path.read_text())
        if row['frame'] != frame or manifest['frame'] != frame or manifest['optimization_steps'] != 200:
            raise ValueError(f'Frame or optimization count mismatch at {frame}')
        init = row['initial_reference']
        if init['retained_count'] != launch['frame0_gaussians'] or init['removed_count']:
            raise ValueError(f'Initial reference changed at frame {frame}')
        trace = row['birth_control']['point_schedule_camera_trace']
        if len(trace) != 200 or trace != base['birth_control']['point_schedule_camera_trace']:
            raise ValueError(f'Training camera trace differs at frame {frame}')
        if args.depth == 0:
            policy = manifest['point_only_ablation']
            if (policy['region_motion'] or policy['gate_learning'] or policy['regional_attributes'] or
                    policy['point_translation_steps'] != 200 or manifest['regional_full_attributes'] is not None):
                raise ValueError(f'Unexpected point-only policy at frame {frame}')
        else:
            policy = manifest['hierarchy_ablation']
            if policy['fixed_depth'] != args.depth or policy['mode'] != f'depth{args.depth}':
                raise ValueError(f'Unexpected fixed depth at frame {frame}')
            diag = row['flat_region_diagnostics']
            active = diag['active_regions_by_depth']
            if not int(active[str(args.depth)]) or any(int(v) for k, v in active.items() if int(k) != args.depth):
                raise ValueError(f'Unexpected active frontier at frame {frame}')
            if any(e['changed_gaussians'] for e in diag['reference_changes']):
                raise ValueError(f'Fixed frontier changed at frame {frame}')
        check = row['forward_decode_check']
        if check['max_abs'] > check['tolerance']:
            raise ValueError(f'Forward/decode check failed at frame {frame}')
        files = [manifest[k] for k in PACKETS if manifest.get(k)]
        if len(files) != len(set(files)):
            raise ValueError(f'Duplicate packet at frame {frame}')
        size = manifest_path.stat().st_size + sum((stream / name).stat().st_size for name in files)
        if size != row['complete_dynamic_update_bytes'] or size != row['encoded_bytes']:
            raise ValueError(f'Dynamic storage accounting mismatch at frame {frame}')
        values = row['evaluation']['test']
        result = {'psnr': float(values['psnr']), 'ssim': float(values['ssim']),
                  'lpips': float(values['lpips']), 'bytes': size,
                  'seconds': float(row['training_seconds']), 'regions': int(row['region_count'])}
        if not all(math.isfinite(result[k]) for k in ('psnr', 'ssim', 'lpips', 'seconds')):
            raise ValueError(f'Non-finite metric at frame {frame}')
        rows.append(result)
    torch.set_num_threads(4)
    state, _ = replay(stream, reference, through=299)
    final = json.loads((stream / 'frame_299.json').read_text())
    if state.digest().hex() != final['decoded_state_sha256']:
        raise ValueError('Independent final decode digest differs')
    baseline = json.loads((args.baseline / 'meetroom_sequence_summary.json').read_text())
    avg = lambda key: fmean(row[key] for row in rows)
    output = dict(scene=args.scene, depth=args.depth, run=str(run), total_frames=300,
                  dynamic_frames=299, frame0_psnr=launch['frame0_dynamic_evaluation_psnr'],
                  psnr_300_frame_mean=fmean([launch['frame0_dynamic_evaluation_psnr'], *[r['psnr'] for r in rows]]),
                  psnr_dynamic_mean=avg('psnr'), ssim_dynamic_mean=avg('ssim'),
                  lpips_dynamic_mean=avg('lpips'), storage_dynamic_kb_per_frame=avg('bytes') / 1000,
                  active_regions_mean=avg('regions'), training_seconds_per_dynamic_frame=avg('seconds'),
                  reference_sha256=digest(reference), reference_bytes=reference.stat().st_size,
                  baseline_run=str(args.baseline), baseline_psnr_300_frame_mean=baseline['psnr_300_frame_mean'],
                  baseline_storage_kb_per_frame=baseline['storage_dynamic_kb_per_frame'],
                  independent_replay_final_sha256=state.digest().hex(),
                  decoded_render_fps=None, complete_playback_fps=None,
                  note='Dynamic storage includes manifests and packets; excludes initial reference and camera warp grids.')
    out = run / 'meetroom_depth_summary.json'
    if out.exists():
        raise FileExistsError(out)
    doc = ROOT / 'docs/experiment' / f"{datetime.now():%Y%m%d}_{cfg.experiment_name}.md"
    method = ('逐点运动对照；禁用区域运动、gate 和区域属性，逐点平移更新 200 步，旋转和属性后 100 步更新。'
              if args.depth == 0 else
              f'候选空间树固定使用 depth{args.depth}，每帧冻结 gate；前 100 步优化区域运动，后 100 步优化区域运动、逐点残差和属性。')
    note = f'''# Meeting Rooms {args.scene} depth{args.depth}：完整 300 帧

## 核心思路与实现

沿用 N3DV depth0–5 消融方案和本场景保存的首帧。{method} 逐帧代码分别为 `pipeline/per_frame_point_only.py` 和 `pipeline/per_frame_hierarchy_ablation.py`，运行时通过环境变量选择；未更改训练机制。配置：`{args.config}`；输出：`{run}`。

## 结果与分析

- 300 帧平均 PSNR：{output['psnr_300_frame_mean']:.4f} dB；动态帧 PSNR：{output['psnr_dynamic_mean']:.4f} dB，SSIM：{output['ssim_dynamic_mean']:.5f}，LPIPS：{output['lpips_dynamic_mean']:.5f}。
- 动态数据平均 {output['storage_dynamic_kb_per_frame']:.3f} KB/帧；首帧参考 {output['reference_bytes']/1e6:.2f} MB；训练 {output['training_seconds_per_dynamic_frame']:.2f} 秒/帧；已解码渲染及完整播放 FPS 尚未测量。
- 对照同场景自适应旧 baseline：PSNR {output['psnr_300_frame_mean']-baseline['psnr_300_frame_mean']:+.4f} dB，动态存储 {output['storage_dynamic_kb_per_frame']-baseline['storage_dynamic_kb_per_frame']:+.3f} KB/帧。已核对同一首帧、逐帧相机序列、冻结策略、实际字节和独立解码终态。

## 限制

depth0 同时取消区域属性并改变逐点运动优化步数；固定深度组与 baseline 的 gate 冻结时间不同，不能将总差异单独归因于空间层级。单场景单次运行不代表整体超越其他方法。首帧候选曾使用测试视角选择，Trimming 还使用额外时间帧；数据预处理和论文口径可能不同。动态存储不含首帧参考及 Trimming / VRheadset 的相机校正网格。
'''
    with doc.open('x', encoding='utf-8') as file:
        file.write(note)
    with out.open('x', encoding='utf-8') as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
        file.write('\n')
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
