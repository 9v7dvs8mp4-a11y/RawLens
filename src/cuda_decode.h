#pragma once
#include "raw_engine.h"

class LibRaw;
namespace profile {struct Correction;}

struct CudaInfo {
    bool available = false;
    int major = 0;
    int minor = 0;
    unsigned long long vramMB = 0;
    std::wstring name;
};

// 探测一次（驱动 + 设备），不做上下文/模块初始化。
const CudaInfo &GetCudaInfo();
size_t CudaShareLimit();
void SetCudaHistoryBudget(bool enable);
void ReleaseCudaFrames(bool idleOnly=false);

// 对已经 open_file + unpack 的 LibRaw 执行 GPU 解码：
// 黑电平、白平衡、AHD 去马赛克、高光混合、色彩矩阵、色调映射与 BGRA 输出。
// 返回 false 表示当前文件/环境不适合 GPU 路径，调用方应回退到 LibRaw CPU 流程。
bool CudaDecodeRaw(LibRaw &raw, const DecodeOptions &opt,
                   const std::atomic<int> *cancelGen, int myGen,
                   std::shared_ptr<ImageData> &out, std::wstring &err,
                   double &processMs, double &displayMs,
                   std::vector<uint16_t> *debugRGB = nullptr,
                   bool lowPriority = false,const profile::Correction *correction=nullptr);
