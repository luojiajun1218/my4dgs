# hicom：Meeting Rooms vrheadset 全 300 帧

使用该项目的模型和训练配置，独立训练首帧并继续训练 299 帧；使用 40,000 点 MVS 初始化，cam00 测试、其余 12 台训练。图像通过软链接读取。加入 COLMAP 相机适配以保留去畸变图像的内外参；没有修改项目原训练代码。

| 指标 | 数值 |
|---|---:|
| 首帧测试 PSNR | 30.9150 dB |
| 全 300 帧测试 PSNR | 29.2635 dB |
| 299 动态帧测试 PSNR | 29.2579 dB |

自制无损 NPZ 动态包 299 个，平均 616.06 KB/帧，不包含首帧；不是论文官方压缩码流。

该运行使用原始共同内参的去畸变 COLMAP 相机，Trimming 和 VRheadset 的本项目最佳结果采用另一套相机标定及图像空间变换；Discussion 的本项目结果还使用训练视角颜色校正。首帧初始化和相机条件不完全相同，不能把 PSNR 差异直接归因于动态方法。MVS 点云生成包含测试相机，故测试视角几何并非严格未见。该结果是本机复现，不等同论文原表。

配置、完整日志、逐帧输出及数据来源：`/home/gamer-02/Documents/DeepLearning/my4dgs/output/meetroom/comparison/queen_hicom_recongs_s2gs_20261122T202218/hicom/vrheadset`；图像输入清单：`/home/gamer-02/Documents/DeepLearning/my4dgs/data/meetroom/legacy_ablation_20261122/meetroom_depth0-5_300frames_20261122T202218/external_inputs/vrheadset/manifest.json`。

本机源码和配置的哈希及可用的 Git 差异：`/home/gamer-02/Documents/DeepLearning/my4dgs/data/meetroom/legacy_ablation_20261122/meetroom_depth0-5_300frames_20261122T202218/external_provenance/hicom`；运行使用的本机代码可能包含此前的修改。

## 逐段结果分析

以帧索引从 0 开始，每 50 帧平均测试 PSNR 依次为 29.657、29.709、29.145、28.831、29.148、29.091 dB；末段比首段低约 0.566 dB，中间存在回升。相同原始相机输入下，本次 QUEEN 首末两段分别为 31.152、30.992 dB，S2GS 分别为 31.411、31.214 dB（两个项目的逐帧原记录仅两位小数）。

本次日志中的增量高斯数量从帧 1–50 平均约 129 个/帧增加到帧 251–299 平均约 259 个/帧。下一帧合并上一帧增量高斯时会裁剪相同数量的低透明度高斯；现有结果不能确定该操作和画质变化的因果关系。NPZ 动态包仅统计保存文件大小，尚未通过独立解码验证可完整重放。
