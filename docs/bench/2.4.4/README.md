# RawLens 2.4.4 · Nikon Z8 回归记录

## 样本和方法

共 17 张有效 Z8 NEF，机型由 LibRaw 验证。压缩标记 3 无损 6 张、13 HE 1 张、14 HE★ 10 张。原片不随包分发。

- [raw.pixls.us](https://raw.pixls.us/) 的 6616、6617、6618 覆盖三种压缩。
- [dkamera](https://www.dkamera.de/testbericht/nikon-z-8/beispielaufnahmen.html) 的六张样片对应 retry1、dk02、dk03、retry4、retry5、dk06。
- [Raw-Files](https://raw-files.com/nikon.html) 的七张 _TJP 原片和 [Leidenschaft Landschaftsfotografie](https://leidenschaft-landschaftsfotografie.de/nikon-z8-test/) 的 DSC_3095（land）均为 HE★。

Ryzen 9 8945HX、RTX 5070 Laptop，Windows x64。通过 tools/z8_probe.cpp 同一解码接口串行显影，OpenMP 6 线程。模式 2 读取实际共享纹理，模式 3 走内存，模式 1 关闭 GPU。测时到引擎返回，不含探针附加的显存读回、CRC 或 UI 绘制。横竖图分别输出 8280×5520 或 5520×8280。以下是同机数据，不能代表 AMD 和 Intel 实机。

## [逐张数据](z8.csv)

单位 ms。首张单列，其余 16 张取中位数。显影含显示转换。old 表示 2.4.3，new 为 2.4.4 CPU/CUDA，final 为 DirectCompute 共享纹理，strip 为测试时强制 512 行分块，ram 为内存路径。

|路径|首张总耗时|显影|总耗时|
|---|---:|---:|---:|
|2.4.3 DirectCompute 边缘导向|273.05|73.2|252.5|
|2.4.4 DirectCompute 边缘导向|256.28|54.5|231.4|
|DirectCompute DHT|333.60|54.6|231.3|
|DirectCompute RCD|329.49|53.2|231.6|
|分块 DHT|274.23|63.4|241.4|
|分块 RCD|272.59|65.4|241.4|
|内存 DHT|698.94|106.9|286.5|
|内存 RCD|688.31|104.9|281.4|
|CUDA DHT|324.80|37.7|218.3|
|CUDA RCD|337.33|41.8|225.6|

旧版 DirectCompute 选 DHT 实际运行边缘导向，选 RCD 会回退 CPU AAHD。新版保留快速模式（选项 14，实际编号 91）。DHT 和 RCD 的方向判定、绿色重建、对角与轴向红蓝插值使用 FP32；后续沿用已有显示管线。DHT 的方向修正、边界与 CUDA 有差异。显存充足时缓存最近一个分辨率的工作纹理；按专用显存四分之一判断能否缓存整帧，低预算改用 512 行加上下各 16 行重叠。Z8 两张 FP32 临时纹理由约 1395 MiB 降到约 137 MiB，另需传感器、线性和显示纹理。小显存实际速度待验证。

## 一致性和性能边界

- DirectCompute 整帧与分块、整帧与内存回读各 34/34 组 BGRA CRC32 匹配。快速模式和旧版 17/17 匹配，CUDA 两算法跨版本 34/34 匹配。
- [逐像素抽检](pixels.txt) 的前四组为 DHT，随后四组 RCD。CUDA 和 DirectCompute 在 6616、6617、6618、_TJP0525 的 RGB 8 位通道平均绝对差为 DHT 0.440–0.476、RCD 0.299–0.307。单通道最大差分别为 138 和 163。diff 为平均绝对差，>10 为绝对差超过 10 的通道数。结果不能证明逐像素等价。
- CPU DHT 17 张首次比较有两张 CRC 不同。复测 _TJP6418 相同，dk06 两版差异位于画面底部 24 行，旧版自身重复也出现不同 CRC。未修改 CPU 去马赛克。本轮 CPU 总耗时中位数从 2024.5 到 2138.4 ms，部分测量和其他测试重叠，因此另做交叉测试。
- cross 文件按 2.4.3、2.4.4、2.4.4、2.4.3 顺序在 6616、6617、6618 上复测。CPU 每轮三张，CUDA 每种算法每轮六张且排除进程首张。总耗时中位数依次为 CPU DHT 2099.85 → 2102.51、CUDA DHT 217.12 → 216.66、CUDA RCD 220.09 → 221.92 ms。差距均小于 1%，无法保证所有配置零回退。

## NEF 异常恢复

将 6616、6618 副本第 641 个压缩段的三字节长度改为 0。旧版退出码 0xC0000005。新版在提交分块前检查段数是否覆盖全部 Bayer 行。若解包失败且 JPEG 完好，标注机内预览，否则报告失败。[恢复记录](recovery.txt) 中 CPU、CUDA 和 DirectCompute 都可继续打开下一张正常原片。此项未覆盖所有损坏方式，也没有收到最初报障者的原片。
