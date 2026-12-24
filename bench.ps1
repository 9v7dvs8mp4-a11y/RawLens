$ErrorActionPreference='Stop'
function Invoke-Compile([string[]]$items){ & g++ @items; if($LASTEXITCODE){throw 'compile failed'} }
$base='-std=c++17 -O3 -march=x86-64 -ffp-contract=fast -municode -mconsole -fopenmp -static -DNDEBUG -DWIN32_LEAN_AND_MEAN -DNOMINMAX -Isrc -Ithird_party/LibRaw-0.22.3 -Ithird_party/zlib-1.3.1' -split ' '
$link='common.o config.o tags.o raw_engine.o cuda_decode.o dx_decode.o crx_gpu.o third_party/LibRaw-0.22.3/lib/libraw.a third_party/zlib-1.3.1/libz.a -ld3d11 -ldxgi -ld2d1 -ldwrite -lwindowscodecs -lole32 -loleaut32 -lshell32 -lshlwapi -ldwmapi -luuid -lgdi32 -luser32 -ladvapi32 -lcomdlg32 -lws2_32' -split ' '
Invoke-Compile ($base+@('-c','src/common.cpp','src/config.cpp','src/tags.cpp','src/raw_engine.cpp','src/cuda_decode.cpp','src/dx_decode.cpp','src/crx_gpu.cpp','src/render.cpp'))
foreach($tool in 'pipeline_test','parity','unpack_audit','quality'){Invoke-Compile ($base+@("tools/$tool.cpp",'render.o')+$link+@('-o',"build/$tool.exe"))}
Invoke-Compile ($base+@('-c','src/app.cpp','src/workers.cpp'))
& windres src/version.rc -O coff -o build/version.o
if($LASTEXITCODE){throw 'windres failed'}
$all=@('build/version.o','app.o','render.o','workers.o')+$link
foreach($tool in 'flip_test','focus_test','app_smoke'){Invoke-Compile ($base+@("tools/$tool.cpp")+$all+@('-o',"build/$tool.exe"))}
Invoke-Compile ($base+@('tools/compare.cpp','render.o')+$link+@('-o','build/compare.exe'))
