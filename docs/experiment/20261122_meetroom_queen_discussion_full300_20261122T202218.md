# queen：Meeting Rooms discussion 全 300 帧

使用本机项目的模型和训练配置，独立训练首帧并继续训练 299 帧；使用 40,000 点 MVS 初始化，cam00 测试、其余 12 台训练。图像通过软链接读取。加入 COLMAP 相机适配以保留去畸变图像的内外参；本次运行未修改该项目的训练代码。本机 QUEEN 目录没有 Git 元数据，不能据此声称代码与官方版本完全一致；本地源码和配置哈希见实验目录 `external_provenance/queen/manifest.json`。

| 指标 | 数值 |
|---|---:|
| 首帧测试 PSNR | 31.7900 dB |
| 全 300 帧测试 PSNR | 32.0445 dB |
| 299 动态帧测试 PSNR | 32.0453 dB |

项目逐帧 PSNR 原始记录只保留两位小数，上表的均值由这些四舍五入的值计算，不能将多出的位数视为原始测量精度。

QUEEN 实际保存的 299 个动态压缩文件平均 9733.00 KB/帧，不包含首帧；尚未独立解码验证。

该运行使用原始共同内参的去畸变 COLMAP 相机，Trimming 和 VRheadset 的本项目最佳结果采用另一套相机标定及图像空间变换；Discussion 的本项目结果还使用训练视角颜色校正。首帧初始化和相机条件不完全相同，不能把 PSNR 差异直接归因于动态方法。MVS 点云生成包含测试相机，故测试视角几何并非严格未见。该结果是本机复现，不等同论文原表。

配置、完整日志、逐帧输出及数据来源：`/home/gamer-02/Documents/DeepLearning/my4dgs/output/meetroom/comparison/queen_hicom_recongs_s2gs_20261122T202218/queen/discussion`；图像输入清单：`/home/gamer-02/Documents/DeepLearning/my4dgs/data/meetroom/legacy_ablation_20261122/meetroom_depth0-5_300frames_20261122T202218/external_inputs/discussion/manifest.json`。
