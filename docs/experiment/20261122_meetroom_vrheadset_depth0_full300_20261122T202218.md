# Meeting Rooms vrheadset depth0：完整 300 帧

## 核心思路与实现

沿用 N3DV depth0–5 消融方案和本场景保存的首帧。逐点运动对照；禁用区域运动、gate 和区域属性，逐点平移更新 200 步，旋转和属性后 100 步更新。 逐帧代码分别为 `pipeline/per_frame_point_only.py` 和 `pipeline/per_frame_hierarchy_ablation.py`，运行时通过环境变量选择；未更改训练机制。配置：`/home/gamer-02/Documents/DeepLearning/my4dgs/data/meetroom/legacy_ablation_20261122/meetroom_depth0-5_300frames_20261122T202218/configs/vrheadset_depth0.yaml`；输出：`/home/gamer-02/Documents/DeepLearning/my4dgs/output/depth0-5/vrheadset/depth0/meetroom_vrheadset_depth0_full300_20261122T202218/20261122T214953_7239b3`。

## 结果与分析

- 300 帧平均 PSNR：30.7391 dB；动态帧 PSNR：30.7338 dB，SSIM：0.94332，LPIPS：0.18473。
- 动态数据平均 16.041 KB/帧；首帧参考 7.18 MB；训练 7.35 秒/帧；已解码渲染及完整播放 FPS 尚未测量。
- 对照同场景自适应旧 baseline：PSNR -1.1200 dB，动态存储 -3.936 KB/帧。已核对同一首帧、逐帧相机序列、冻结策略、实际字节和独立解码终态。

## 限制

depth0 同时取消区域属性并改变逐点运动优化步数；固定深度组与 baseline 的 gate 冻结时间不同，不能将总差异单独归因于空间层级。单场景单次运行不代表整体超越其他方法。首帧候选曾使用测试视角选择，Trimming 还使用额外时间帧；数据预处理和论文口径可能不同。动态存储不含首帧参考及 Trimming / VRheadset 的相机校正网格。
