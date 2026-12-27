#pragma once
#include <algorithm>
#include <cstdint>

// UI-thread only. Keep a short moving average per browsing session.
// A cache hit means a complete frame, not an outstanding decode.
struct PrefetchPolicy {
    double unpack=0, gpu=0, interval=0, hits=0;
    unsigned frames=0, steps=0;
    uint64_t nextProbe=0, lastTurn=0, lastSkip=0;
    bool pressure=false, history=false;
    static double average(double old,double value,bool first){
        return first ? value : old + (value-old)*0.2;
    }
    void decoded(double cpuMs,double gpuMs){
        if(!(cpuMs>0 && gpuMs>0))return;
        unpack=average(unpack,cpuMs,!frames);
        gpu=average(gpu,gpuMs,!frames);
        ++frames;
    }
    void step(uint64_t elapsed,bool adjacent,bool hit){
        if(!adjacent || elapsed>=450){steps=0;return;}
        interval=average(interval,double(elapsed),!steps);
        hits=average(hits,hit?1.:0.,!steps);
        ++steps;
    }
    void memory(uint64_t available,uint64_t budget,uint64_t used,uint64_t frame){
        // Hysteresis prevents cycling at the boundary. Zero means unknown.
        uint64_t reserve=std::max<uint64_t>(1024ull<<20,frame*4);
        uint64_t slack=budget>used?budget-used:0;
        pressure=(available && available<reserve*(pressure?2:1)) ||
                 (budget && slack<frame*(pressure?2:1));
    }
    int depth(int limit) const {
        if(pressure)return std::min(limit,1);
        if(frames<4 || steps<4)return limit;
        // At high hit rates avoid keeping an entire burst in flight.
        // Otherwise cover the measured service time plus one spare frame.
        double pace=std::max(interval,gpu);
        int target=1+int(std::min(8.,(unpack+gpu)/std::max(1.,pace))+0.999);
        if(hits>0.75 && interval>gpu*1.5)target=std::max(2,target-1);
        else if(hits<0.25)++target;
        return std::min(limit,std::max(2,target));
    }
};
