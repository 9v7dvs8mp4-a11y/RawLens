# 在 Windows x64 上构建

实测环境为 w64devkit 2.0.0、GCC 14.2.0。解压 [w64devkit](https://github.com/skeeto/w64devkit/releases)，将它的 bin 目录加入当前 PowerShell 的 PATH，在仓库根目录运行以下命令。

```powershell
$env:JOBS = '10'
sh build.sh
.\build\RawLens.exe
```

JOBS 控制 LibRaw 编译并发数，内存不足时可调小。脚本先从 third_party 编译 LibRaw 与 zlib，再链接 Windows 桌面程序。默认构建使用仓库中的 GPU 内核头文件，无需本机安装 CUDA SDK。切换编译器后建议在全新的源码目录重建。

## 单文件版

2.3.13 起使用随源码提供的 LibRaw 扩展读取对焦距离。上面的构建命令直接生成单文件 EXE，不再需要外置元数据组件。LibRaw 的数据结构有变动，请使用本仓库版本并完整重编译，避免混用历史版本的静态库和对象文件。

## 修改 GPU 内核后

修改 HLSL 后，从根目录执行以下命令更新着色器头文件，然后重新运行主构建。

```powershell
g++ tools/compile_dx.cpp -ld3dcompiler -o build/compile_dx.exe
.\build\compile_dx.exe
g++ tools/compile_crx.cpp -ld3dcompiler -o build/compile_crx.exe
.\build\compile_crx.exe
```

修改 [CUDA 内核](../build/cuda/kernels/cuda_decode.cu) 后需要 Python 3 和支持 sm_86、sm_120 的 NVIDIA 工具链。将 NVRTC 及配套 DLL 放在 build/cuda/toolchain/nvrtc，将 ptxas.exe 放在 build/cuda/toolchain/bin，再执行以下命令。

```powershell
gcc build/cuda/nvrtc/mknvrtc.c -o build/cuda/nvrtc/mknvrtc.exe
python build/cuda/rebuild.py
sh build.sh
```

## 复测解码

先完成主构建。将 6 张不同的、支持 CRX 显存直连的 CR3 副本放入本地 samples 目录。建议在新的 PowerShell 窗口运行，环境变量仅用于本轮测试。

```powershell
.\bench.ps1
$photos = (Get-ChildItem .\samples\*.CR3 | Sort-Object Name).FullName
.\build\unpack_audit.exe @photos
foreach ($mode in 'auto','directcompute') {
    $env:RAWLENS_GPU = $mode
    $env:RAWLENS_CRX = 'cpu'
    .\build\parity.exe @photos
    if ($LASTEXITCODE) { throw "Parity failed ($mode)" }
    foreach ($crx in 'cpu','gpu') {
        $env:RAWLENS_CRX = $crx
        .\build\pipeline_test.exe @photos
        if ($LASTEXITCODE) { throw "Pipeline failed ($mode, $crx)" }
        Copy-Item build/pipeline.log "build/$mode-$crx.txt"
    }
}
```

[流水线测试](../tools/pipeline_test.cpp) 使用隐藏窗口和共享设备，先预热第一张，再按 1、3、3、1 个工作线程各解码整组，每个工作线程设置 4 个 OpenMP 线程。每种并发度取两轮总耗时的算术平均，吞吐量等于张数除以平均秒数。总时间使用 GetTickCount64，短测试存在计时粒度和缓存误差。gpu 和 shared 分别统计 GPU 输出和共享纹理的张数，resident 统计 Bayer 数据驻留显存的张数。

[一致性测试](../tools/parity.cpp) 单独走可读回的 BGRA 输出，比较同一后端两种 CRX 路径的像素字节及场景增益。自动模式实际选择的后端以 cuda 和 dx 字段为准。[样本摘要](bench/frames.txt) 包含尺寸、ISO、解包状态与像素校验值。原片未公开，换用自己的照片可复测方法，耗时会有差异。

## 2.1.1 合成测试

完成主构建与 bench.ps1 后，在新建的 build/chart-test 文件夹运行以下命令。Python 3 只需标准库。脚本会在当前目录写入测试 DNG 和像素数据，请使用空目录。测试三个模式需要支持 CUDA 和 DirectCompute 的设备。

```powershell
g++ -O3 ../../tools/score.cpp -o score.exe
python ../../tools/sweep.py
```

## 2.3.0 跨版本回归

分别在两个版本的目录里完成主构建和 bench.ps1。准备专门的翻图副本目录，至少 3 张 RAW，第一张按文件名排在最前。以下命令在 2.3.0 根目录使用 PowerShell 运行。替换路径为本地副本位置。

```powershell
$photos = (Get-ChildItem .\samples -File -Filter *.CR3 | Sort-Object Name).FullName
python tools/regression.py ..\RawLens-2.2.1\build .\build @photos --texture --flip $photos[0]
```

两个版本均需有 unpack_audit.exe、compare.exe 和 flip_test.exe。脚本在新建的临时目录中运行，生成的参考帧按每批 6 张释放。需预留至少 6 张完整 BGRA 图的临时空间。输入为支持的 Bayer RAW，先核对解包状态、尺寸和传感器校验值，再比较全尺寸像素、增益、后端和直方图。--texture 要求 CUDA 共享纹理。省略该项可测试一般内存输出。--flip 可省略，启用时使用旧新版交替顺序，并对新版测试 8 次快速跳转。测试不会操作原图的保留与评分数据。

## 2.3.1 CUDA 预取路径复测

以 2.3.0 为基准，使用 2.3.1 的脚本和 compare.exe，两个版本先分别执行 bench.ps1。准备可以走 CUDA 共享纹理的 Bayer CR3 副本。将上面的 --texture 替换成 --stage。每批额外解码一次首张用于初始化，临时空间按 7 张完整图像准备。候选版在每张照片上检查是否经过异步上传，未经过则退出并返回错误。可单独设置 RAWLENS_NO_STAGE=1 对照正常浏览的同步上传路径，回归脚本会移除该环境变量。

## 2.3.6 CRX 解包和取消复测

请给新旧两版分别链接相同的测试工具，使用副本目录，保留旧版的 LibRaw 静态库作为对照。下列命令从项目根目录运行，需先按上文编译依赖，并在 PowerShell 中把测试用 CR3 绝对路径数组赋给 `$photos`。使用与构建应用相同的 MinGW 工具链。

```powershell
$flags = '-std=c++17 -O3 -march=x86-64 -ffp-contract=fast -static -fopenmp -DLIBRAW_NOTHREADS -DLIBRAW_FORCE_OPENMP -Ithird_party/LibRaw-0.22.3' -split ' '
$libs = 'third_party/LibRaw-0.22.3/lib/libraw.a third_party/zlib-1.3.1/libz.a -lws2_32' -split ' '
g++ @flags tools/crx_rice_test.cpp @libs -o build/crx_rice_test.exe
g++ @flags -municode tools/cancel_test.cpp @libs -o build/cancel_test.exe
./build/crx_rice_test.exe
./build/cancel_test.exe @photos
```

- crx_rice_test 用确定性生成的符号测试码流末尾、转义、预测更新、残差及读取位置，并对照中值预测的比较条件。此工具直接包含对应版本的 crx.cpp，不要另外显式链接 crx.o。
- cancel_test 使用四个 OpenMP 线程，在实际解包期间使任务失效。记录计划取消时间、实际发信号时间和从发信号到解包返回的时间，单位为毫秒。解包必须以取消状态退出。若文件过小或取消信号到达时任务已结束，工具会报错。
- 仅在无损 CR3 样片测试中设置环境变量 RAWLENS_TEST_BANDS=1，可以用计数回调代替实验性 GPU 重建并检查取消后是否仍发起重建。结束后清除此变量。
- 在上文的 flip_test 测试环境中设置 RAWLENS_TEST_REVERSE=1，传入至少 45 张副本目录中的首张照片，测试跨区跳转后立即反向选择。先清除该变量再测试常规顺序翻图或 RAWLENS_TEST_SEEK=1 模式。
