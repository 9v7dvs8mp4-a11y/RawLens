<p align="center"><img src="docs/RawLens.png" alt="RawLens 图标" width="112"></p>
<h1 align="center">RawLens 2.3.4</h1>
<p align="center">为高速连拍选片设计的 Windows RAW 浏览器</p>
<p align="center"><a href="src/">应用源码</a> · <a href="docs/BUILD.md">编译与复测</a> · <a href="docs/bench/">实测记录</a> · <a href="THIRD_PARTY.md">开源致谢</a> · <a href="LICENSE">GPL-3.0-only</a></p>

拍完一组飞鸟，先看姿态，再放大到 100% 检查眼睛和羽毛的焦点，最后留下最清晰的那一张。RawLens 把这几个动作放在同一个窗口里。你查看当前照片时，程序可以在后台解码相邻照片。

## 2.3.4 佳能全尺寸显影与翻图

在 RTX 5070 Laptop GPU 上，以 45 张约 4500 万像素的 R5 和 R5 Mark II CR3 对照 2.3.3。批量全尺寸显影从 17.19 提升到 20.40 张/秒，包含窗口绘制的连续翻图从 14.87 提升到 18.72 张/秒。批量八轮中四轮低于 20 张/秒。全尺寸输出逐像素一致。

[两种测速口径、浮点校验和实验记录](docs/2.3.4.md)

## 2.3.3 佳能 CRX 和自适应预取

减少解包行复制，加入 SIMD 逆量化和逆小波计算，分开调度 CUDA 上传与显影。自动模式根据实际解码耗时、翻图节奏、缓存命中率及内存压力调整预取。20 张 CR3 的独立解包平均用时降低 13.6%，51 张观鸟 CR3 连续切换平均等待降低 6.1%，完整像素与 2.3.2 一致。

[硬件条件、对照试验和限制](docs/2.3.3.md)

## 2.3.2 CUDA 显示输出

合并锐化、直方图统计和纹理通道转换。51 张观鸟 CR3 连续翻图平均用时从 61.88 ms 降至 59.83 ms，24 张组平均用时也有下降，但该组 P95 增加了 5.52 ms。73 张 RAW 全尺寸输出与 2.3.1 一致。

[测试条件、逐帧数据和限制](docs/2.3.2.md)

## 2.3.1 佳能 CR3 连续翻图

按物理核心数的一半设置预取线程池，根据显存预算与翻图节奏控制实际任务量。改进 CRX 位流读取，符合条件的 CUDA 后台任务可以在上一张显影时上传下一张 RAW。

[实测结果、限制与复测方法](docs/2.3.1.md)

## 2.3.0 解码与翻图

新增尼康 14 位无损 NEF 快速解包、索尼 ARW6 分块并行和 OM 位流快读。优化佳能 CR3 并发读取、尼康 HE 中间缓存、CUDA 同步和快速跳图任务取消。原有快捷键及显影设置延续使用。

[2.3.0 实测与已知限制](docs/2.3.0.md) · [自动化回归测试](tools/regression.py)

**[下载此前已发布的 2.2.1 Windows x64 版](https://github.com/9v7dvs8mp4-a11y/RawLens/releases/download/v2.2.1/RawLens-2.2.1.exe)** · [2.2.1 发布页与源码包](https://github.com/9v7dvs8mp4-a11y/RawLens/releases/tag/v2.2.1)

## 从 2.1.4 升级到 2.2.1

- **对焦点与连拍**　按 Z 在 100% 与全图间切换。在「设置」中开启焦点跟随，放大翻图时自动定位到下一张的对焦区域。没有可靠位置时居中。
- **新机型与压缩 RAW**　新增尼康 HE / HE*、索尼 ARW6 解码和 OM 系统 ORI 浏览。Z8、Z9、α7 V 和 OM-1 Mark II 的 22 张样片全部完成 RAW 显影。OM-1 II 样片暂未读到可靠对焦位置。
- **自定义快捷键**　在「设置 → 自定义快捷键」选择功能后直接按键，支持组合键、冲突交换和恢复默认，共 41 个位置。

**批量清理提醒**　ORF 和 ORI 的保留标记相互独立，请分别核对。

[完整升级说明](docs/upgrade-2.2.1.md) · [对焦点使用说明](docs/2.2.0.md) · [兼容性与性能实测](docs/2.2.1.md)

## 从 2.0.5 升级到 2.1.4

**连续翻图平均等待缩短 34.4%。** 同一台电脑上，两版分别浏览同一组 24 张佳能 CR3，每版记录 92 次向右翻图。最慢的那部分翻图改善更明显，P95 等待缩短了 52.9%。

| 指标 | 2.0.5 | 2.1.4 |
|---|---:|---:|
| 平均等待 | 109.33 ms | 71.67 ms |
| 中位等待 | 97.43 ms | 63.34 ms |
| P95 等待 | 266.28 ms | 125.37 ms |
| 使用共享纹理 | 72 / 92 | 92 / 92 |

新版改进 CR3 解包和连续翻图调度，复用 CUDA 共享纹理，重写 GPU RCD，并在相机矩阵转换后保留浮点色彩。沿用 2.0.5 的平滑与捕获锐化策略以及 2.1.2 的色调映射。

以上为 Ryzen 9 8945HX 与 RTX 5070 Laptop GPU 上的隐藏窗口测试，不含首张和屏幕刷新。详见 [完整升级对照](docs/upgrade-2.1.4.md)、[逐帧数据](docs/bench214/vs205/) 和 [画质核对](docs/2.1.4.md)。

## 从整组连拍找到一张好照片

| 操作 | 默认快捷键 | 用途 |
| --- | --- | --- |
| 打开文件夹、前后翻图 | O、← / → | 在胶片条中定位照片，查看直方图、EXIF 和解码信息 |
| 检查细节 | Z（可自定义） | 在实际像素和适应窗口之间切换，拖动画面检查焦点 |
| 比较同组曝光 | L | 在 AgX 模式锁定当前增益，便于观察连拍之间的亮度差异 |
| 保留、评分 | Q 或空格、1–5、0 | 切换保留标记、打星、清除评分，保留键可自定义 |
| 清理 | Del | 将当前照片移入回收站 |

**批量清理按保留标记判断。** 评分和保留是两个独立操作。使用右下角的批量清理前，请核对未保留张数，并做好备份。

## 解码速度从哪里来

- **让 CPU 和 GPU 同时工作。** [后台任务](src/workers.cpp) 预取相邻照片，[RAW 引擎](src/raw_engine.cpp) 组织解包、去马赛克、颜色变换与输出。程序可按本机硬件推荐性能设置，也可在菜单里恢复初始设置。
- **减少全尺寸画面往返。** 这组测试中每张 BGRA 输出约 172 MiB。设备与路径兼容时，[渲染器](src/render.cpp) 可以直接使用共享纹理，减少把整幅画面读回内存再上传的开销。
- **给不同显卡提供入口。** [CUDA](src/cuda_decode.cpp) 和 [DirectCompute](src/dx_decode.cpp) 提供两条 GPU 路径，后者可用于支持相应 Direct3D 11 功能的 AMD、Intel 和 NVIDIA 设备。另有 CPU 回退。CR3 显存直连（U）与 X-Trans GPU 去马赛克（X）为实验功能。
- **保留选片时的颜色判断依据。** 可切换 AgX 与 RawLens 曲线，选择相机矩阵，优先读取本机 [Adobe Standard DCP](src/dcp.h)（P），或开启显示器 ICC（I）。实际效果取决于相机、配置文件与显示设备。

## 2.0.5 历史测试 · 在同一台机器上对比四种路径

Windows x64 · Ryzen 9 8945HX · GeForce RTX 5070 Laptop GPU · 驱动 621.01 · Canon EOS R5 Mark II · 6 张不同的 CR3 · ISO 100–1000。每张输出 180,489,344 字节。每种并发度测两轮，表中为整组平均耗时。

| GPU 后端 | CRX 重建 | 单路 | 三路 | 三路吞吐 | 相对同路径单路 |
| --- | --- | ---: | ---: | ---: | ---: |
| CUDA | [CPU](docs/bench/auto-cpu.txt) | 1156 ms | 648.5 ms | 9.25 张/秒 | 1.78× |
| CUDA | [GPU 显存直连](docs/bench/auto-gpu.txt) | 1078.5 ms | 711 ms | 8.44 张/秒 | 1.52× |
| DirectCompute | [CPU](docs/bench/directcompute-cpu.txt) | 1101.5 ms | 578 ms | 10.38 张/秒 | 1.91× |
| DirectCompute | [GPU 显存直连](docs/bench/directcompute-gpu.txt) | 1133 ms | 578 ms | 10.38 张/秒 | 1.96× |

**三路并发在四组测试中都更快。** CUDA 单路开启显存直连后节省了 77.5 ms，三路时却多用了 62.5 ms。DirectCompute 三路的两种路径耗时相同。显存直连将部分 [CRX 重建](src/crx.hlsl) 工作交给 GPU，CPU 仍参与熵解码。表中四组都使用 GPU 显影。

**切换 CRX 路径会改变像素吗？** 在 [CUDA](docs/bench/parity-auto.txt) 和 [DirectCompute](docs/bench/parity-directcompute.txt) 各自内部，逐张比较 CPU 重建和显存直连的结果。12 组对照共检查 2,165,872,128 个 BGRA 字节，差异为 0，各对照组的场景增益相同。该测试只验证同一后端内这两条路径的一致性。不同后端之间的输出、相机原厂软件的色彩表现，以及其他显卡上的速度仍需单独测试。

## 获取源码与运行

解压此版本的源码包。安装 w64devkit 并将 bin 加入 PATH 后，在项目根目录运行以下命令。

```powershell
sh build.sh
.\build\RawLens.exe
```

[构建与复测指南](docs/BUILD.md) 包含编译环境、GPU 内核重建方法和测试命令。仓库提供源代码及匿名测试记录，测试原片与本机设置未上传。

## 开源致谢与联系

感谢 **LibRaw、dcraw、zlib、Blender 与 AgX 社区、w64devkit、MinGW-w64、GCC 和 libgomp** 的开发者。详见[项目链接、第三方许可与源码修改记录](THIRD_PARTY.md)。

RawLens 自有代码采用 [GNU GPL v3.0](LICENSE)（GPL-3.0-only）。欢迎通过 [Issues](https://github.com/9v7dvs8mp4-a11y/RawLens/issues) 反馈问题，请附上机型、RAW 格式、显卡、驱动版本和复现步骤。

**小红书号 4144059530**

## 可以请作者喝杯咖啡

<p align="center">
  <img src="docs/coffee.jpg" alt="微信收款码" width="280">
</p>
