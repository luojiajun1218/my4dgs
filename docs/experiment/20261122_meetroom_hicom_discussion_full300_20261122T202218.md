# hicom：Meeting Rooms discussion 全 300 帧

使用该项目的模型和训练配置，独立训练首帧并继续训练 299 帧；使用 40,000 点 MVS 初始化，cam00 测试、其余 12 台训练。图像通过软链接读取。加入 COLMAP 相机适配以保留去畸变图像的内外参；没有修改项目原训练代码。

| 指标 | 数值 |
|---|---:|
| 首帧测试 PSNR | 31.3371 dB |
| 全 300 帧测试 PSNR | 28.7998 dB |
| 299 动态帧测试 PSNR | 28.7913 dB |

自制无损 NPZ 动态包 299 个，平均 899.81 KB/帧，不包含首帧；不是论文官方压缩码流。

该运行使用原始共同内参的去畸变 COLMAP 相机，Trimming 和 VRheadset 的本项目最佳结果采用另一套相机标定及图像空间变换；Discussion 的本项目结果还使用训练视角颜色校正。首帧初始化和相机条件不完全相同，不能把 PSNR 差异直接归因于动态方法。MVS 点云生成包含测试相机，故测试视角几何并非严格未见。该结果是本机复现，不等同论文原表。

配置、完整日志、逐帧输出及数据来源：`/home/gamer-02/Documents/DeepLearning/my4dgs/output/meetroom/comparison/queen_hicom_recongs_s2gs_20261122T202218/hicom/discussion`；图像输入清单：`/home/gamer-02/Documents/DeepLearning/my4dgs/data/meetroom/legacy_ablation_20261122/meetroom_depth0-5_300frames_20261122T202218/external_inputs/discussion/manifest.json`。

本机源码和配置的哈希及可用的 Git 差异：`/home/gamer-02/Documents/DeepLearning/my4dgs/data/meetroom/legacy_ablation_20261122/meetroom_depth0-5_300frames_20261122T202218/external_provenance/hicom`；运行使用的本机代码可能包含此前的修改。

## 逐段结果分析

以帧索引从 0 开始，每 50 帧平均测试 PSNR 依次为 29.858、29.279、29.174、28.714、28.088、27.685 dB；末段比首段低约 2.173 dB，说明本次复现随时间出现明显画质下降。对相同原始相机输入，本次 QUEEN 首末两段分别为 31.721、32.121 dB，S2GS 分别为 31.779、31.589 dB（这两个项目的逐帧原记录仅两位小数）。三者的变化趋势不同，现有数据不能确定 HiCoM 下降的具体原因；动态运动拟合、增量高斯及误差累积等均需进一步核查。NPZ 动态包仅统计保存文件大小，尚未通过独立解码验证可完整重放。

代码及日志核对：本次配置每个动态帧以 100 步训练共享形变，再以 100 步训练增量高斯；下一帧开始时将上一帧增量高斯合并，并按增量数量裁剪透明度最低的高斯以控制总数。日志中增量高斯数量从帧 1–50 平均约 441 个/帧增加到帧 251–299 平均约 1,560 个/帧。增量需求增长与画质下降同时出现，可作为检查固定预算裁剪和动态拟合的线索；现有日志不能证明两者存在因果关系。
