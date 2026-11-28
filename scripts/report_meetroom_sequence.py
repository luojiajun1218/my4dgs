"""Record a completed 300-frame Meeting Rooms run and its experiment note."""

import json
import math
import statistics
import sys
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]


def mean(values):
    numbers = [float(x) for x in values]
    if not numbers or not all(math.isfinite(x) for x in numbers):
        raise ValueError("Incomplete or non-finite sequence metrics")
    return statistics.fmean(numbers)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python scripts/report_meetroom_sequence.py <scene> <config.yaml>")
    scene, config_path = sys.argv[1:]
    if scene not in ("discussion", "trimming", "vrheadset"):
        raise ValueError("Unknown Meeting Rooms scene")
    cfg = OmegaConf.load(config_path)
    experiment = ROOT / Path(cfg.output_dir) / cfg.experiment_name
    launch = json.loads((experiment / "launch_manifest.json").read_text())
    if launch["scene"] != scene:
        raise ValueError("Experiment scene differs from the launch manifest")
    runs = [p for p in experiment.iterdir() if p.is_dir() and (p / "frame_summary").is_dir()]
    if len(runs) != 1:
        raise ValueError("Expected exactly one run directory")
    run = runs[0]
    rows = [json.loads(p.read_text()) for p in (run / "frame_summary").glob("frame_*.json")]
    rows.sort(key=lambda row: row["frame"])
    if [row["frame"] for row in rows] != list(range(1, 300)):
        raise ValueError("The complete dynamic sequence must contain frames 1 through 299")
    if any(row["initial_reference"]["retained_count"] != launch["frame0_gaussians"] or
           row["initial_reference"]["removed_count"] != 0 for row in rows):
        raise ValueError("The selected frame-zero population was not preserved at bootstrap")
    test = [row["evaluation"]["test"] for row in rows]
    psnrs = [row["psnr"] for row in test]
    reference = run / "frame_storage" / "rigid_tree" / "reference_frame0.npz"
    if not reference.is_file():
        raise ValueError("Missing encoded initial reference")
    out = {
        "scene": scene,
        "run": str(run),
        "total_frame_count": 300,
        "dynamic_frames": 299,
        "frame0_dynamic_metric_psnr": launch["frame0_dynamic_evaluation_psnr"],
        "frame0_png_joint_rgb_psnr": launch["frame0_png_joint_rgb_psnr"],
        "psnr_dynamic_mean": mean(psnrs),
        "psnr_300_frame_mean": mean([launch["frame0_dynamic_evaluation_psnr"], *psnrs]),
        "ssim_dynamic_mean": mean(row["ssim"] for row in test),
        "lpips_dynamic_mean": mean(row["lpips"] for row in test),
        "storage_dynamic_kb_per_frame": mean(row["encoded_bytes"] for row in rows) / 1000,
        "reference_bytes": reference.stat().st_size,
        "training_seconds_per_dynamic_frame": mean(row["training_seconds"] for row in rows),
        "decoded_render_fps": None,
        "complete_playback_fps": None,
        "metric_note": "PSNR uses libgs float-image evaluation; the saved-PNG RGB-joint frame-zero score is separate.",
        "rate_loss_weight": float(cfg.module.rigid_tree.rate_loss_weight),
    }
    comparison_note = ""
    if "_rate004_" in cfg.experiment_name:
        base_suite = ROOT / "output/experiments/meetroom_300frames_20261122T120246"
        plan_path = base_suite / "suite_plan.json"
        if not plan_path.is_file():
            plan_path = ROOT / "output/meetroom/metadata/meetroom_300frames_20261122T120246/suite_plan.json"
        plan = json.loads(plan_path.read_text())
        baseline = next(item for item in plan["outputs"] if item["scene"] == scene)
        baseline_experiment = base_suite / baseline["experiment"]
        if not baseline_experiment.is_dir():
            baseline_experiment = ROOT / "output/meetroom" / scene / baseline["experiment"]
        summaries = list(baseline_experiment.glob("*/meetroom_sequence_summary.json"))
        if len(summaries) != 1:
            raise ValueError("Expected one completed baseline summary for comparison")
        previous = json.loads(summaries[0].read_text())
        out["baseline_summary"] = str(summaries[0])
        out["psnr_delta_vs_baseline_db"] = out["psnr_300_frame_mean"] - previous["psnr_300_frame_mean"]
        out["storage_delta_vs_baseline_kb_per_frame"] = out["storage_dynamic_kb_per_frame"] - previous["storage_dynamic_kb_per_frame"]
        comparison_note = (f"与同场景上一轮完整 300 帧对照相比，存储损失权重从 0.008 调整为 "
                           f"{out['rate_loss_weight']:.3f}，其余训练配置保持一致。"
                           f"平均 PSNR 变化 {out['psnr_delta_vs_baseline_db']:+.4f} dB，"
                           f"动态存储变化 {out['storage_delta_vs_baseline_kb_per_frame']:+.2f} KB/帧。"
                           "两次比较使用同一首帧和相同数据处理；单次运行不能证明因果。")
    (run / "meetroom_sequence_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    warp_note = ("渲染使用首帧配套的相机校正网格；可见贡献在变换前的虚拟图像上统计。"
                 if launch["camera_warp_renderer"] else "训练视角使用首帧配套的颜色校正。")
    note = f'''# Meeting Rooms {scene}：完整 300 帧训练

## 核心思路与实现

沿用 N3DV baseline 的区域共享运动、逐点残差和逐帧 200 步全属性更新；从已保存的 15,000 步首帧恢复，初始化时不再按透明度删点。空间候选层级根据本场景首帧构建，平移学习率按场景尺度调整。{warp_note}

运行入口为 `scripts/run_meetroom_sequence.py`，配置为 `{Path(config_path).name}`。实验输出：`{run}`。

## 结果

- 300 帧平均 PSNR：{out['psnr_300_frame_mean']:.4f} dB；第 1–299 帧平均 PSNR：{out['psnr_dynamic_mean']:.4f} dB。两者按动态评测的浮点图像口径计算。
- 第 1–299 帧平均 SSIM：{out['ssim_dynamic_mean']:.4f}，LPIPS：{out['lpips_dynamic_mean']:.4f}。
- 动态数据平均存储：{out['storage_dynamic_kb_per_frame']:.2f} KB/帧；首帧参考文件：{out['reference_bytes'] / 1e6:.2f} MB。
- 动态帧平均训练时间：{out['training_seconds_per_dynamic_frame']:.2f} 秒/帧。已解码渲染 FPS 和包含解码的完整播放 FPS 尚未测量。

## 分析与限制

本次用于建立 Meeting Rooms 的完整序列结果；单次实验不证明自适应层级造成指标变化。首帧候选曾使用测试相机选择；不同论文的数据处理及评测口径可能不同。需要结合逐帧指标和已解码渲染测速进一步分析。

{comparison_note}

相机校正网格是额外共享数据，未计入动态码流的逐帧存储。
'''
    doc = ROOT / "docs" / "experiment" / f"20261122_{cfg.experiment_name}.md"
    with doc.open("x") as stream:
        stream.write(note)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
