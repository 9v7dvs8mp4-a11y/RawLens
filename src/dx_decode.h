#pragma once
#include "raw_engine.h"
#include <d3d11.h>
class LibRaw;
namespace profile {struct Correction;}
std::shared_ptr<ID3D11Device> ComputeDevice();
const std::wstring& ComputeName();
size_t ComputeShareLimit();
bool PreferCuda();
bool GpuAvailable();
bool ComputeDecodeRaw(LibRaw&,const DecodeOptions&,const std::atomic<int>*,int,
                      const profile::Correction&,std::shared_ptr<ImageData>&,double&,double&);

void EnableCrx(bool,LibRaw* resident=nullptr);
ID3D11Texture2D* CrxSensor();
void ReleaseCrxSensor();
void EndCrx();
bool CrxGpuUsed();
