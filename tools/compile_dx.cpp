#include <windows.h>
#include <d3dcompiler.h>
#include <cstdio>
#include <string>
int main(){
    std::string header="#pragma once\n// Generated from src/develop.hlsl using tools/compile_dx.cpp\n";
    D3D_SHADER_MACRO match[]={{"MATCH_CUDA","1"},{nullptr,nullptr}};
    for(int variant=0;variant<2;variant++)
    for(auto name:{"Maximum","Green","Develop","Display","Finish","Direction","BayerGreen","Diagonal","BayerDevelop","ChromaDown","ChromaH","ChromaV","DisplayIso","DirectionIso"}){
        std::string key(name);
        if(!variant && key=="DirectionIso")continue;
        if(variant && key!="DirectionIso" && key!="Display" && key!="Direction" && key!="BayerGreen" &&
           key!="Diagonal" && key!="BayerDevelop")continue;
        ID3DBlob *code=nullptr,*error=nullptr;
        HRESULT hr=D3DCompileFromFile(L"src/develop.hlsl",variant?match:nullptr,nullptr,name,"cs_5_0",
                 D3DCOMPILE_ENABLE_STRICTNESS|D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&code,&error);
        if(error){fprintf(stderr,"%s\n",(char*)error->GetBufferPointer());error->Release();}
        if(FAILED(hr))return 1;
        printf("%s %zu\n",name,code->GetBufferSize());
        header+="static const unsigned char dx"+std::string(name)+(variant?"Match":"")+"[]={\n";
        for(size_t i=0;i<code->GetBufferSize();i++){
            header+=std::to_string(((unsigned char*)code->GetBufferPointer())[i])+",";
            if(i%32==31)header+="\n";
        }
        header+="};\n";code->Release();
    }
    FILE *out=fopen("src/dx_shaders.h","wb");
    if(!out)return 2;
    bool ok=fwrite(header.data(),1,header.size(),out)==header.size();
    return fclose(out)||!ok;
}
