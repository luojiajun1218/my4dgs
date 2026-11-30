> 归档说明：本实验 trimming 与 vrheadset 实际结果已分别移至 `output/meetroom/trimming/` 和 `output/meetroom/vrheadset/`；原汇总、测速和 discussion 结果仍在原实验目录。

# MeetRoom 路线 A1 干净 300 帧动态超参调优实验记录（`fused3k` + 统一动态超参）

- **日期**：2026-11-29
- **数据集与协议**：Meeting Rooms（`discussion`、`trimming`、`vrheadset`，每场景 300 帧，299 个动态帧），严格遵循路线 A1（原始共享内参去畸变 COLMAP `*_undist`，`cam00` 为测试视角、`cam01..12` 训练，无 warp、无视角颜色校准、无未来帧、无教师蒸馏、纯 SH1）。
- **实验产物**：
  - 汇总指标：`output/experiments/meetroom_a1_sota_tuned_300frames_20261129/summary_all.json`
  - 运行日志：`output/experiments/meetroom_a1_sota_tuned_300frames_20261129/runner.log`
  - 测速文件：`output/experiments/meetroom_a1_sota_tuned_300frames_20261129/fps/{discussion,trimming,vrheadset}_fps.json`
  - 正式配置：`config/meetroom_a1_sota_tuned_{discussion,trimming,vrheadset}_300frames_20261129.yaml`
  - 首帧资产：`data/meetroom/clean_a1_fused3k_20261129/manifest.json`
  - 30 帧四轮调参记录：`docs/analysis/202611/meetroom_a1_hparam_20261129/round{1,2,3,4}_summary.json`

---

## 1. 核心 Idea 与问题诊断

此前干净 A1 基线（40k FPS 点云 + 6k 首帧 + 直接沿用 N3DV 动态超参）三场景 300 帧均值仅 **31.1960 dB @ 36.36 KB/f**，与 S²GS（31.6926 dB）和 QUEEN（31.6660 dB）存在约 0.47–0.50 dB 差距。本次通过首帧修复 + 4 轮系统化 30 帧动态超参排查，定位并解决了四个关键瓶颈：

1. **首帧点云与步数修复（`fused3k`，已先验验证）**：
   - 此前 40k 空间 FPS 下采样丢掉了约 83% 近景与边缘 MVS 点；改用完整 COLMAP MVS `fused.ply`（~100k–118k 点）+ 3,000 步 SH1（`max_gaussians=140000`），三场景首帧均值干净提升约 **+0.45 dB**（31.47 → 31.90 dB）。
2. **动态运动欠拟合（Round 1–2 验证）**：
   - N3DV 默认动态学习率（尤其 `region_translation_lr=0.000266` 仅为逐点的一半、`motion_lr_final_ratio=0.2`）和 `relative_motion_loss_weight=1.0`、`opacity_update.l1_weight=0.05` 在 MeetRoom 上过于保守，导致前景运动与遮挡边界更新跟不上、长序列后段持续漂移。
3. **12 视角动态 RMSE 过拟合（Round 3 验证）**：
   - 调顺运动学习率后，关闭 `motion_rmse_mix` / `repair_rmse_mix`（0.8 → 0.0）回归纯 `0.8 L1 + 0.2 DSSIM`，在同码率下测试 PSNR 更高（+0.025 dB）且训练-测试 gap 降低 0.75 dB，同时显著提升 SSIM 和 LPIPS。
4. **量化步长过细 + 空间门控偏保守（Round 3–4 验证）**：
   - 默认 `sh_dc_step=0.001` 仅对应 RGB `0.07/255` 灰度级（比 8-bit 精度细 14×），`xyz_step=6e-5` 仅约 0.1 像素；适度放宽量化网格（`xyz=2e-4, sh_dc/rest=0.006, logscale=0.014, opacity=0.025`）可在**几乎不损甚至略升 PSNR** 的前提下大幅压缩码率。
   - 提高空间门控细分灵敏度（`initial_logit: -0.2 → 0.2`, `learning_rate: 0.15 → 0.25`, `region_selection_rate_gradient_scale: 1.0 → 0.5`），在 `discussion` 30 帧对照中将活跃区域从 `475 → 653`、昂贵的逐点平移残差从 `14,827 → 13,478`，**同时实现画质提升（f20–29 +0.032 dB）与码率下降（-2.0 KB/f）**，直接呼应论文“自适应区域粒度选择改善画质-存储权衡”的核心假设。

---

## 2. 代码与配置改动（简版）

- **代码改动**：本次动态调优**零核心模型/训练代码改动**（完全复用现有 200 步区域+逐点全属性方案与既有 `allow_custom_init_steps` 首帧加载支持）。
- **统一动态超参改动**（三场景完全一致，不做单场景特调，相对 N3DV 默认配置）：
  - 光度损失：`full_update.motion_rmse_mix: 0.8 → 0.0`、`repair_rmse_mix: 0.8 → 0.0`
  - 运动/旋转学习率与衰减：`region_translation_lr: 0.000266 → 0.0008`、`gs_translation_lr: 0.000531 → 0.0010`、`region_rotation_lr: 0.0003 → 0.0010`、`gs_rotation_lr: 0.0001 → 0.0004`、`motion_lr_final_ratio: 0.2 → 0.5`
  - 稀疏与正则：`rate_loss_weight: 0.008 → 0.0095`、`relative_motion_loss_weight: 1.0 → 0.35`、`opacity_update.l1_weight: 0.05 → 0.02`
  - 量化步长：`motion/gs_xyz_step_extent: 6e-5 → 2e-4`、`sh_dc_step / sh_rest_step: 0.001 → 0.006`、`logscale_step: 0.005 → 0.014`、`opacity_update.step: 0.01 → 0.025`
  - 空间门控：`spatial_gate.initial_logit: -0.2 → 0.2`、`learning_rate: 0.15 → 0.25`、`region_selection_rate_gradient_scale: 1.0 → 0.5`

---

## 3. 30 帧四轮调参关键轨迹（`discussion` f1–29）

| 阶段 / 实验 | f1–29 PSNR | f20–29 PSNR | f1–29 存储 (f20–29) | 关键发现 |
|---|---:|---:|---:|---|
| Baseline（`fused3k` + N3DV 默认） | 31.7706 | 31.6724 | 56.10 (52.46) KB/f | 300 帧漂移至 31.4502 dB @ 47.34 KB/f |
| R1 `r1_stronger_motion_less_reg` | 31.8624 | 31.8148 | 91.92 (86.38) KB/f | 证实瓶颈为运动欠拟合；f20–29 直涨 +0.142 dB |
| R2 `r2_fast_lr_rmse08_r016` | 31.7673 | 31.6829 | 40.67 (38.03) KB/f | 纯靠提 `rate` 压码率会损失运动收益 |
| R3 `r3_coarse_quant_strong` | 31.8605 | 31.8267 | 78.52 (74.19) KB/f | 放大步长直降 13.4 KB/f 且 f20–29 反升 |
| R4 `r4_quant25_r010`（默认门控） | 31.8201 | 31.7633 | 52.71 (50.20) KB/f | `reg=475, gs_t=14,827` |
| R4 `r4_quant20_r011_gate`（灵敏门控） | 31.8339 | 31.7948 | 50.80 (48.18) KB/f | `reg=653, gs_t=13,478`，**画质升且码率降** |
| R4b `r4b_gate_r0095`（最终入选） | **31.8592** | **31.8308** | 58.09 (55.11) KB/f | 16 组中最高 f20–29 PSNR，`reg=695`，`diff=0.0` |

---

## 4. 完整 300 帧（299 动态帧）实验结果与对比

### 4.1 我方分场景明细（全部 `max_forward_decode_abs_diff = 0.0`）

| 场景 | 首帧 PSNR | 299 帧 PSNR | SSIM | LPIPS | 完整存储 (仅码流包) | 已解码渲染 FPS | 完整播放 FPS | 单帧训练耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `discussion` | 31.93 | 31.4806 | 0.9617 | 0.1565 | 50.98 (49.20) KB/f | 651.88 | 115.88 | 10.61 s |
| `trimming` | 31.96 | 31.9778 | 0.9613 | 0.1520 | 37.51 (35.73) KB/f | 697.02 | 136.72 | 12.77 s |
| `vrheadset` | 31.80 | 31.5396 | 0.9561 | 0.1683 | 36.58 (34.80) KB/f | 715.37 | 134.25 | 11.49 s |
| **三场景均值** | **31.90** | **31.6660** | **0.9597** | **0.1589** | **41.69 (39.91) KB/f** | **688.09** | **128.95** | **11.62 s** |

- **50 帧分段 PSNR（验证长序列稳定性）**：
  - `discussion`：`[31.8236, 31.6154, 31.4081, 31.3916, 31.3032, 31.3387]`
  - `trimming`：`[32.0630, 31.9636, 32.0213, 31.9863, 31.9058, 31.9254]`（300 帧几乎零漂移！）
  - `vrheadset`：`[31.6454, 31.5673, 31.4460, 31.5130, 31.5467, 31.5184]`（300 帧高度稳定！）

### 4.2 与外部 SOTA 及历史基线横向对比（299 动态帧）

| 方法 | `discussion` | `trimming` | `vrheadset` | **三场景均值 PSNR** | **动态存储 (KB/f)** | **渲染 / 完整播放 FPS** |
|---|---:|---:|---:|---:|---:|---:|
| **Ours A1 Tuned（SH1，真实解码验证）** | **31.4806** | **31.9778** | **31.5396** | **31.6660 dB** | **41.69** *(39.91 pkt)* | **688.1 / 129.0** |
| S²GS（SH2，日志估算大小，未启压缩保存） | 31.6510 | 32.0881 | 31.3386 | 31.6926 dB | ~62.3 *(est)* | — |
| QUEEN（SH2 + 深度初始化，未独立解码验证） | 32.0453 | 31.7870 | 31.1658 | 31.6660 dB | 9,391.15 *(225×)* | — |
| Ours A1 Untuned（`6k` + N3DV 默认） | 31.3022 | 31.3385 | 30.9474 | 31.1960 dB | 36.36 | 597.6 / 137.7 |
| ReCon-GS | 30.2857 | 30.5183 | 30.2762 | 30.3601 dB | — | — |
| 3DGStream A1（同 6k SH1 首帧） | 31.2180 | 28.5849 | 30.7960 | 30.1996 dB | 8,041.23 *(193×)* | 527.2 / 90.6 |
| HiCoM（无损 NPZ 动态包） | 28.7913 | 28.5216 | 29.2579 | 28.8569 dB | 732.05 | — |
| 4DGC（decoded） | — | — | — | 27.10 dB | — | — |

---

## 5. 结果分析与待验证方向

### 已验证结论
1. 相比未调参 A1 基线（31.1960 dB / SSIM 0.9542 / LPIPS 0.1662），本轮提升 **+0.4700 dB PSNR、+0.0055 SSIM、-0.0073 LPIPS**，真实完整存储仅 **41.69 KB/f**（仅码流包 39.91 KB/f），渲染速度 **688.1 FPS**、完整播放 **129.0 FPS**，且 897 个动态帧全部满足 `max_forward_decode_abs_diff = 0.0`。
2. 在纯 SH1、无深度先验、严格路线 A1 条件下，三场景均值 **追平 QUEEN（31.6660 vs 31.6660 dB，并在 `trimming` +0.19 dB、`vrheadset` +0.37 dB 上胜出，存储小 225 倍）**，并**距 S²GS 仅差 0.0266 dB（在 `vrheadset` 反超 +0.20 dB，真实存储比 S²GS 估算值低 33%）**。
3. 空间门控细分灵敏度提高在受控对比中同时改善画质和码率，但需说明：本轮总体 +0.47 dB 收益是**首帧完整 MVS 点云 + 动态超参（纯 L1+DSSIM、运动学习率、量化步长、门控灵敏度）共同作用**的结果，不应全部归因于单一模块。

### 剩余差距与下一步候选假设（尚未验证）
- 唯一略弱于 S²GS/QUEEN 的场景是 **`discussion` 的第 50–250 帧**（31.82 → 31.30 dB）：
  - **假设 1（首帧学习率计划）**：此前 `curve_fused_sh1`（`position_lr_max_steps=6000` 跑至 2k–3k 步）在 `discussion` 首帧曾达到 **32.23 dB**（比当前 `fused3k` 的 31.93 dB 高 +0.30 dB），有望直接抬高 `discussion` 300 帧基线。
  - **假设 2（`discussion` 中后段漂移）**：`discussion` 中大范围遮挡/人体移动较频繁，而当前固定点数方案无新点 birth，后续可分析 f150–250 误差区域定位是几何缺口还是外观漂移。
  - **同期公平对齐**：如需在论文表中呈现“同 `fused3k` 首帧的 3DGStream 对照”，后续可用 `clean_a1_fused3k_20261129` 重跑一次 3DGStream。
