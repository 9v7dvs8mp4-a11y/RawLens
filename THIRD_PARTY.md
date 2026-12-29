# 第三方代码与致谢

RawLens 自有代码采用 [GPL-3.0-only](LICENSE)。下列项目保留各自版权及许可。

## 随源码提供

- [LibRaw 0.22.3](https://www.libraw.org/) 提供 RAW 容器解析、元数据、解包及图像处理基础。感谢 LibRaw LLC 和所有贡献者。这里按 [LGPL 2.1](third_party/LibRaw-0.22.3/LICENSE.LGPL) 使用，保留上游 [CDDL 1.0](third_party/LibRaw-0.22.3/LICENSE.CDDL) 选项与 [版权说明](third_party/LibRaw-0.22.3/COPYRIGHT)。感谢 Dave Coffin 的 [dcraw](https://www.dechifro.org/dcraw/)、Jacek Gozdz 的 DCB 和 FBDD、Roland Karlsson 的 X3F 代码以及 Adobe DNG SDK 贡献的代码。各文件中的许可声明随源码保留。
- 2.2.1 将 [zidage/LibRaw 的解码器](https://github.com/zidage/LibRaw/tree/57a6d51f8358af4c6bc7ec693a8d1ddeead9af4d/src/decoders) 移植至内附的 LibRaw 0.22.3。感谢 Dmitri Sotnikov、Yurun Zi、Jiang Yaogeng 与 LibRaw LLC。涉及 nikon_he、nikon_he_decoder.cpp、sony_arw6.cpp 和相关识别、机型参数与构建修改。沿用上述 LibRaw 许可与各文件原有声明。RawLens 对尼康数据范围及失败返回做了额外检查。
- 2.4.10 修改内附 LibRaw 的 xtrans_demosaic.cpp，调整 CPU 同质性统计和邻域求和，保留原有插值规则。
- 2.4.9 修改内附 LibRaw 的 crx.cpp、fuji_compressed.cpp 和 sony_arw6.cpp，涉及子带提交、取消处理、熵解码和逆小波重建。保留原文件许可及版权声明。
- 2.4.8 修改内附 LibRaw 的 crx.cpp、sony_arw6.cpp 和 internal/rawlens_job.h，增加前台子带并行、任务标记及 ARW6 逐行小波重建。原文件保留各自版权和许可。
- 2.4.7 修改内附 LibRaw 的 rawlens_nef.h、nikon_he_coefficient_decode.cpp、crx.cpp、decoders_libraw_dcrdefs.cpp、generic.cpp 和 fuji_compressed.cpp，涉及 NEF、CR3、ARW 及 RAF 的解包与校验。保留原有许可。
- 2.4.6 修改内附 LibRaw 的 decoders_dcraw.cpp 和 nikon_he_decode.cpp，在 internal/rawlens_nef.h 增加 14 位无损 NEF 并行解包，并将 HE 的两步重建改为局部行缓冲。原有第三方文件保留版权和许可。
- 2.3.0 修改内附 LibRaw 的 crx.cpp、decoders_dcraw.cpp、nikon_he_decode.cpp、sony_arw6.cpp 与 olympus14.cpp，增加独立数据流锁、解包查表、紧凑缓冲区、分块并行和位流快读。internal/rawlens_job.h 为本地任务取消接口，沿用 LGPL 2.1。
- 2.3.1 调整 LibRaw 的 crx.cpp，优化 Rice 位流补充窗口，保留原有许可证。
- 2.3.6 修改 LibRaw 的 crx.cpp，增加非渐进式子带的 Rice 快速读取与预测查表、等价的中值边缘预测，以及分块和逐行取消检查。修改沿用上游许可。
- 2.3.13 在 LibRaw 的 libraw_types.h、canon.cpp、exif_gps.cpp、nikon.cpp 与 init_close_utils.cpp 内增加拍摄距离字段、读取和清理，修改沿用上游许可。感谢 [ExifTool](https://exiftool.org/) 提供的标签文档和对照工具。本版运行时不依赖 ExifTool 或 Perl。
- [zlib 1.3.1](https://zlib.net/) 提供压缩数据处理支持。感谢 Jean-loup Gailly 和 Mark Adler。见 [zlib 许可](third_party/zlib-1.3.1/LICENSE)。

本仓库仅收录构建所用的上游源码及相关文档。与 [LibRaw 官方源码包](https://www.libraw.org/data/LibRaw-0.22.3.tar.gz) 对照，RawLens 在 2026-12-22 整理发布时标记了以下改动。

| 文件 | 改动 |
| --- | --- |
| [crx.cpp](third_party/LibRaw-0.22.3/src/decoders/crx.cpp) | 优化 CRX 位读取、并行处理和 GPU 重建接口。2.1.4 进一步复用 Rice 预测信息并按 CPU 能力选择 BMI2 与 LZCNT 路径 |
| [decoders_dcraw.cpp](third_party/LibRaw-0.22.3/src/decoders/decoders_dcraw.cpp) | 让各解码实例单独持有位读取状态 |
| [dng.cpp](third_party/LibRaw-0.22.3/src/decoders/dng.cpp) | 为符合条件的无损 JPEG RGB DNG 分块引入并行解包 |

## 技术参考与工具

- 感谢 Troy Sobotka、EaryChow 和 [Blender](https://www.blender.org/) 社区公开的 AgX 工作。RawLens 在 [色调映射代码](src/raw_engine.cpp) 中独立实现相关数学变换。
- 感谢 [w64devkit](https://github.com/skeeto/w64devkit)、[MinGW-w64](https://www.mingw-w64.org/)、[GCC](https://gcc.gnu.org/) 与 [libgomp](https://gcc.gnu.org/onlinedocs/libgomp/) 提供 Windows 编译环境和 OpenMP 运行支持。
- 平台接口包括 Microsoft Direct3D 11、DirectCompute、Direct2D、DirectWrite、WIC 和 NVIDIA CUDA。仓库提供 RawLens 的着色器、CUDA 内核源码和生成的头文件，不附带显卡驱动、CUDA 工具链或 Adobe 相机配置文件。

- 2.1 的 RCD 算法参考 Luis Sanz Rodríguez 的 [RCD-Demosaicing](https://github.com/LuisSR/RCD-Demosaicing)。历史版本 2.1.0 的实验实现已移除。感谢 Emil Martinec 的 AMaZE 和 [librtprocess](https://github.com/CarVac/librtprocess/blob/master/src/demosaic/amaze.cc) 贡献者。
