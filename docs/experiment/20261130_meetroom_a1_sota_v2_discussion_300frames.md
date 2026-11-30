> 归档说明：本实验 discussion 实际结果已移至 `output/meetroom/discussion/`；原实验目录保留日志和测速。

# MeetRoom `discussion` 路线 A1 300 帧 SOTA v2 实验记录（2500 步首帧 + 防透明度死亡）

- **日期**：2026-11-30
- **实验目录**：`output/experiments/meetroom_a1_sota_v2_300frames_20261129/`
- **配置文件**：`config/meetroom_a1_sota_v2_discussion_300frames_20261129.yaml`
- **首帧资产**：`data/meetroom/clean_a1_fused2500_20261129/discussion/ckpt-0-2500.pth`
- **测速文件**：`output/experiments/meetroom_a1_sota_v2_300frames_20261129/fps/discussion_fps.json`
- **100 帧消融记录**：`docs/analysis/202611/meetroom_a1_disc_boost_20261129/summary_100f.json`

---

## 1. 核心 Idea 与问题定位

在上一版（SOTA v1）中，`discussion` 前 50 帧已超过 S²GS（31.82 > 31.78 dB），但 f101–299 漂移至 31.30–31.41 dB，拖累 299 帧均值为 31.4806 dB。通过检查 `rigid-ckpt-{1,99,199,299}` 与静态/动态像素误差分解，定位出两个根因：

1. **大量高斯在固定点数下被“永久透明化杀死”**：SOTA v1 的 `opacity_update.l1_weight=0.02, step=0.025, lr=0.01` 过于激进，到第 299 帧时 **`19.95%` 的高斯不透明度掉至 `<0.01`**，在无 birth 方案下永久失活，造成静态墙面与前景边缘出现持续误差。
2. **首帧增密时机与位置学习率衰减**：完整 `fused.ply` 点云在 `from_step=500, position_lr_max_steps=6000, max_gaussians=150000` 配方下训练 2,500 步（纯 SH1，无泄漏），`discussion` 首帧测试 PSNR 可达 **~32.21 dB**（比 3k 版的 31.93 dB 高 +0.28 dB），而静态背景仍占 `discussion` 约 75–84% 的总 MSE。

---

## 2. 配置改动（相对 SOTA v1，零核心代码改动）

- **首帧**：`from_step=500, until_step=2400, position_lr_max_steps=6000, num_init_steps=2500, max_gaussians=150000, sh_degree=1, seed=0`（148,159 个保留高斯）。
- **防透明度死亡与码率微调**：
  - `opacity_update.step: 0.025 → 0.01`
  - `opacity_update.l1_weight: 0.02 → 0.06`
  - `opacity_update.learning_rate: 0.01 → 0.005`
  - `full_update.point_dc_rate_scale: 4.0 → 3.5`
  - `full_update.point_logscale_rate_multiplier: 2.0 → 1.8`
  - `rigid_tree.rate_loss_weight: 0.0095 → 0.0105`

---

## 3. 实验结果与对比（`discussion`，299 动态帧）

| 方法 | 299 帧 PSNR | SSIM | LPIPS | 动态存储 (KB/f) | f299 死亡高斯 (`opa<0.01`) | 渲染 / 完整播放 FPS |
|---|---:|---:|---:|---:|---:|---:|
| **Ours A1 SOTA v2（SH1，真实解码 `diff=0.0`）** | **31.6637** | **0.9622** | **0.1539** | **54.99** *(仅包 53.21)* | **8.06%** | **646.87 / 114.45** |
| S²GS（SH2，日志估算，未启压缩保存） | 31.6510 | — | — | ~87.0 *(est)* | — | — |
| QUEEN（SH2 + 深度初始化） | 32.0453 | — | — | 9,733.00 *(177×)* | — | — |
| Ours A1 SOTA v1（`fused3k` + 调参） | 31.4806 | 0.9617 | 0.1565 | 50.98 *(仅包 49.20)* | 19.95% | 651.88 / 115.88 |
| Ours A1 未调参基线（`6k` + N3DV 默认） | 31.3022 | 0.9561 | 0.1640 | 50.01 | — | 570.95 / 129.29 |

- **50 帧分段 PSNR**：`[31.8811, 31.7936, 31.6663, 31.5635, 31.5103, 31.5655]`（Frame 299 单帧仍达 **31.8010 dB**；对比 SOTA v1 `[31.8236, 31.6154, 31.4081, 31.3916, 31.3032, 31.3387]`，中后段每段提升 **+0.17 至 +0.26 dB**）。
- **码流构成**：`motion=31.50 KB/f`、`fullattr=18.62 KB/f`、`opacity=2.75 KB/f`（较 v1 降超一半）、`manifest=1.78 KB/f`。

---

## 4. 结论与下一步

1. **已验证结论**：2,500 步首帧配方 + 防透明度死亡使 `discussion` 300 帧提升 **+0.1831 dB**（31.4806 → **31.6637 dB**），**反超 S²GS（31.6510 dB）**，高斯死亡率由 `19.95%` 降至 `8.06%`，且存储比 S²GS 估算值低 37%。
2. **跨场景统一性**：为保证论文表格三场景严格采用完全相同的首帧与动态超参（零单场景特调），下一步需用同一套 SOTA v2 配方补跑 `trimming` 与 `vrheadset` 300 帧及测速。
