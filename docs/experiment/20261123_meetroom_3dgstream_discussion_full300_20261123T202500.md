# Meeting Rooms discussion：3DGStream 全 300 帧

沿用 N3DV 复现的共享首帧和 150 + 100 步训练，使用本项目保存的该场景 15000 步首帧、相同的场景点云分位 AABB。输入为原始去畸变图像与 COLMAP 相机，cam00 测试，其他 12 个相机训练；以软链接引用图像。首帧候选使用过测试视角选择。与选中首帧训练时的颜色校正或 Trimming / VRheadset 相机与图像变换不同，此处使用原始去畸变图像和原始相机，因此第一帧和动态设置不完全一致，比较时须保留这个限制。

动态帧平均 PSNR 31.3291 dB，含首帧全 300 帧 31.3344 dB。逐动态帧 NTC 和新增高斯文件 8058.83 KB，首帧 PLY 13696.60 KB；每动态帧训练 7.17 秒；已解码渲染 / 完整播放 387.34 / 86.92 FPS。回放与训练保存图像的最大 MAE 为 0.000981。

存储是原生文件实测，不含完整中间 PLY，并非论文压缩码率。完整播放包含读取、解码、更新和渲染，文件缓存已预热，不含显示。结果和日志：`/home/gamer-02/Documents/DeepLearning/my4dgs/output/meetroom/comparison/3dgstream_4dgc_20261123T202500/3dgstream/discussion`。
