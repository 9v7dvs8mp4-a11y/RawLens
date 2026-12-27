// In-memory geometry checks. No RAW files, display window or image decoder required.
#include "app.h"
#include <cstdio>
#include <cmath>

struct MenuTest {
    static int check(App& app) {
        app.configPath_.clear();
        auto &l=app.layout_;
        l.thumbGap=10; l.thumbH=64;
        l.strip.top=100; l.strip.bottom=188;
        app.ArrangeStrip(true);
        if(l.thumbCount || !l.frames.empty())return 1;
        int cases=0, centered=0, edges=0, compact=0, hits=0;
        double maxError=0;
        for(float width:{340.f,455.f,640.f,831.5f,960.f,1467.f,2220.f,3500.f}){
            l.viewport=D2D1::RectF(0,0,width,100);
            const double left=94, right=width-22, budget=right-left;
            for(int n:{1,2,5,9,17,64,601}){
                app.files_.resize(n);
                for(int pattern=0;pattern<5;++pattern){
                    app.thumbs_.clear();
                    std::vector<double> start(n), w(n);
                    for(int i=0;i<n;++i){
                        auto &path=app.files_[i].path;
                        path=std::to_wstring(i);
                        int type=pattern<2 ? pattern : (i*7+pattern*3)%6;
                        int sizes[][2]={{260,173},{120,180},{160,160},{260,120},{260,80},{0,0}};
                        auto data=std::make_shared<ThumbData>();
                        data->w=sizes[type][0];data->h=sizes[type][1];
                        if(data->w)app.thumbs_[path]=data;
                        double aspect=data->w?double(data->w)/data->h:1.5;
                        w[i]=std::min(width-2*left,aspect*l.thumbH);
                        if(i)start[i]=start[i-1]+w[i-1]+l.thumbGap;
                    }
                    const double extent=start.back()+w.back();
                    for(int j=0;j<2*n;++j){
                        int i=app.current_=j<n?j:2*n-1-j;
                        app.ArrangeStrip(true);
                        ++cases;
                        int k=i-l.thumbFirst;
                        if(k<0 || k>=l.thumbCount || l.thumbCount!=int(l.frames.size()))return 2;
                        const auto r=l.frames[k];
                        const double mid=(r.left+r.right)*.5, laneCenter=width*.5;
                        double expected;
                        if(extent<=budget){
                            ++compact;
                            expected=left+(budget-extent)*.5+start[i]+w[i]*.5;
                        }else{
                            double target=std::max(left,laneCenter-w[i]*.5)+w[i]*.5;
                            expected=start[i]+w[i]*.5+std::clamp(target-start[i]-w[i]*.5,right-extent,left);
                            if(std::abs(expected-laneCenter)<.01)++centered;
                            else ++edges;
                        }
                        maxError=std::max(maxError,std::abs(mid-expected));
                        if(maxError>.01 || r.left<left-.01 || r.right>right+.01){
                            printf("width %.1f n %d pattern %d index %d got %.4f expected %.4f\n",width,n,pattern,i,mid,expected);
                            return 3;
                        }
                        for(int t=0;t<l.thumbCount;++t){
                            auto box=l.frames[t];
                            if(box.left<left-.01 || box.right>right+.01)return 4;
                            if(t && std::abs(box.left-l.frames[t-1].right-l.thumbGap)>4.01)return 4;
                            const float x=(std::max(box.left,l.strip.left+86)+std::min(box.right,l.strip.right-14))*.5f;
                            if(app.ThumbAt(x,144)!=l.thumbFirst+t)return 5;
                            ++hits;
                        }
                        if(app.ThumbAt(l.strip.left+60,144)!=-1 || app.ThumbAt(l.strip.right-5,144)!=-1)return 6;
                    }
                    app.current_=n/2;
                    for(int i=0;i<n;i+=3){
                        l.thumbFirst=i;
                        app.ArrangeStrip(false);
                        if(app.current_!=n/2 || l.thumbCount<1 || l.thumbFirst>i)return 7;
                        int first=l.thumbFirst;
                        app.ArrangeStrip(false);
                        if(l.thumbFirst!=first)return 8;
                    }
                }
            }
        }
        printf("layouts=%d centered=%d edges=%d compact=%d hits=%d maxError=%.6f DIP\n",cases,centered,edges,compact,hits,maxError);
        return 0;
    }
};
int wmain(){ App app; return MenuTest::check(app); }
