# RawLens 2.4.5 · Z8 解包与显影回归

## 样本与边界

沿用 [2.4.4 的 17 张公开原片及来源](../2.4.4/README.md)，1 张 HE、10 张 HE★ 和 6 张无损压缩 NEF，横竖图共 17 张，8280 × 5520 或 5520 × 8280。Ryzen 9 8945HX，RTX 5070 Laptop，Windows x64，DirectCompute 通过 RAWLENS_GPU=directcompute 强制选择。没有 AMD、Intel 实机结果。此处测量到显影接口返回，未包含用户界面呈现或测试工具额外的纹理读取和校验。

## HE 与 HE★ 解包

之前各块的熵解码可以并行，垂直逆小波在 ordered 区域中依次交接两行。现在前一块写入相邻块开头两行的前三个子带，后一块只写这两行的第四个子带。其余完整行归当前任务。全部块写完后再读出重建结果。系数解码每次最多读 32 位，查表展开四个系数，并合并非零系数的符号读取。未增加指令集要求，未改动 CUDA 或无损 NEF 解包算法。

[unpack.csv](unpack.csv) 依次测试 base、parallel、planes、planes、parallel、base。base 是 2.4.4，parallel 仅调整逆小波调度和内存写入，planes 另加入位平面和符号批量解码。每一项取 11 张 HE / HE★ 两轮共 22 次的中位数，单位 ms。

|线程|2.4.4|分块并行|2.4.5|用时减少|
|---|---:|---:|---:|---:|
|6|140.57|128.44|108.06|23.1%|
|16|118.12|87.98|80.81|31.6%|

各线程数下两项改动逐张比较两轮均值，均为 11/11 提速。HE 单张在 6、16 线程下分别从 128.50 到 97.28、118.82 到 75.68 ms，只有一个 HE 样本。HE★ 分别为 140.92 到 108.43、117.81 到 81.56 ms。无损组分别为 157.24 到 159.58、160.07 到 159.59 ms，不计入提速。204 次解包的 Bayer 八路滚动校验与同图基准匹配。另用 tools/he_coeff_test.cpp 对照分步实现，1,048,576 组、4,194,304 个系数和后续读取位置全部通过。

## DirectCompute

保留 Shader Model 5.0。常规 Bayer 画面使用分奇偶方向修正、按原始颜色位置选择的 DHT 插值和 CUDA 相同的显示量化方式。没有新增滤镜。ISO 400 起使用原显示算法，原因是 CUDA 有单独的高感处理，本次未复刻，ISO 4500 与 25600 两张图试用新 DHT 时平均误差略增。旧着色器仍嵌入程序，驱动创建新着色器失败时使用原程序。未更改 X-Trans 和快速模式。

[workspaces.csv](workspaces.csv) 按正反顺序比较额外复用一张显示中间纹理（axis245）、不复用（nocache245）和全设备强制 512 行（band245）。各模式的同图 CRC32 匹配。按每轮排除首张后的显影中位数，复用方案两轮 DHT 为 50.39、45.89 ms，不复用为 55.57、56.69 ms，强制分块为 57.51、57.05 ms。保留显示中间纹理复用，要求缓存估算不超过专用显存的四分之一。Z8 多缓存约 174 MiB，方向或大小变化时释放不匹配的纹理。仍按显存选择整帧或分块。

[final.csv](final.csv) 的 0–3 轮是 2.4.4、2.4.5、2.4.5、2.4.4 的 DirectCompute 交叉实测，6 线程。以下中位数包含每轮第一张，单位 ms。

|算法|全部 17 张旧 → 新|11 张高效率旧 → 新|6 张无损旧 → 新|
|---|---:|---:|---:|
|DHT|240.31 → 193.72|240.84 → 185.05|236.94 → 228.01|
|RCD|240.44 → 182.25|241.72 → 178.48|235.27 → 224.31|

每轮排除首张后仅看显影及显示转换，DHT 56.38 → 54.19 ms，RCD 56.82 → 46.61 ms。DHT 单轮有波动。第 4 轮 CUDA 分别为 40.57、45.06 ms，第 5 轮强制分块，第 6 轮回读内存。两算法合计 34 组分块、34 组内存输出均与对应共享纹理 CRC32 一致。CUDA 输出与旧版 34/34 一致。另见 [CPU 检查](cpu.txt)，前两行是人为损坏的副本。

## 逐像素对照

[pixels.csv](pixels.csv) 是候选着色器与旧版各自对照 CUDA 的 RGB 8 位误差。逐图比较所有通道，不含 Alpha。按最终 GPU 输出 CRC32 匹配后整理为 [final_pixels.csv](final_pixels.csv)，shader 表示实际使用的算法版本。两张高感片的最终 DirectCompute 输出与 2.4.4 一致。另 15 张两种算法的平均绝对误差逐张下降。全 17 张的逐图平均绝对误差中位数为 DHT 0.5082 → 0.0934，RCD 0.3090 → 0.0583。全组均值分别为 1.4909 → 1.1336 和 1.1625 → 0.9481。高感片仍存在明显差异，局部通道最大差可达 255。与 CUDA 更接近不能证明与现场色彩完全一致。

[render.csv](render.csv) 为候选阶段的记录，axis245 是高感分流前的候选版，strip245 是强制分块候选版。最终数据请以 final.csv 为准。

## 复测

先按 [构建说明](../../BUILD.md) 生成静态库。用 w64devkit 的 sh 在源码根目录运行以下命令。

~~~sh
g++ -O3 -std=c++17 -static -fopenmp -Ithird_party/LibRaw-0.22.3 tools/he_coeff_test.cpp third_party/LibRaw-0.22.3/lib/libraw.a -o build/he_test.exe
./build/he_test.exe
g++ -O3 -std=c++17 -static -municode -fopenmp -Ithird_party/LibRaw-0.22.3 tools/he_audit.cpp third_party/LibRaw-0.22.3/lib/libraw.a third_party/zlib-1.3.1/libz.a -lws2_32 -o build/he_audit.exe
./build/he_audit.exe 6 /path/to/photos/*.NEF
~~~

显影探针使用 tools/z8_probe.cpp 作为控制台入口，按 build.sh 的编译参数去除 src/main.cpp、src/app.cpp、src/workers.cpp，将 -mwindows 和窗口子系统链接选项换为 -mconsole。模式 1 为 CPU、2 为共享纹理、3 为内存。算法 11 为 DHT、13 为 RCD。输入顺序见 CSV。
