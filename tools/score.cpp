#include <cstdio>
#include <cmath>
#include <algorithm>
#include <string>
using namespace std;
using P=unsigned char[4];
P a[1024*1024],b[1024*1024];
void read(string s,int i,P*p){FILE*f=fopen((s+to_string(i)+".bin").c_str(),"rb");if(!f)exit(2);fread(p,4,1048576,f);fclose(f);}
double l(P&p){return .0722*p[0]+.7152*p[1]+.2126*p[2];}
int main(){
for(auto s:{"chart11-","chart13-","chart14-","chartdx-"}){
read(s,0,a);printf("%s\n",s);
for(int u=1;u<=4;u++){
double col=0,amp=0;for(int v=0;v<4;v++){double real=0,im=0,mean=0,clr=0;int N=200*200;
for(int y=256*v+28;y<256*v+228;y++)for(int x=256*(u-1)+28;x<256*u-28;x++){
auto&p=a[y*1024+x];double phase=.2*M_PI*u*(cos(v*M_PI/12)*x+sin(v*M_PI/12)*y);
real+=cos(phase)*(l(p)-120);im+=sin(phase)*(l(p)-120);clr+=max({p[0],p[1],p[2]})-min({p[0],p[1],p[2]});}
col+=clr/N;amp+=2*hypot(real,im)/N;}
printf("%.2f/%.2f ",col/4,amp/4);}puts("");}}
