import sys
phase=int(sys.argv[1]) if len(sys.argv)>1 else 0
import math,struct,array
d={}
def add(tag,t,*v):
 if t==2:b=v[0]+b'\0'
 else:b=struct.pack('<'+{1:'B',3:'H',4:'I',5:'I',10:'i'}[t]*len(v),*v)
 d[tag]=(t,len(b)//{1:1,2:1,3:2,4:4,5:8,10:8}[t],b)
for tag,v in [(256,1024),(257,1024),(258,16),(259,1),(262,32803),(277,1),(278,1024),(50778,21)]:add(tag,3,v)
add(271,2,b'Test');add(272,2,b'Chart');add(50708,2,b'Test Chart')
add(273,4,4096);add(279,4,2097152)
add(50706,1,1,4,0,0);add(50707,1,1,1,0,0);add(33421,3,2,2);add(33422,1,0,1,1,2);add(50717,4,65535)
add(50721,10,*[k for v in (324045,-153714,-49853,-96927,187601,4156,5564,-20403,105723) for k in (v,100000)])
add(50728,5,1,1,1,1,1,1)
head=b'II*\0\x08\0\0\0'+struct.pack('<H',len(d));ex=b''
for tag,(t,n,b) in sorted(d.items()):
 head+=struct.pack('<HHI',tag,t,n)
 if len(b)>4:
  head+=struct.pack('<I',14+12*len(d)+len(ex));ex+=b+b'\0'*(len(b)%2)
 else:head+=b.ljust(4,b'\0')
with open('chart.dng','wb') as f:
 f.write((head+bytes(4)+ex).ljust(4096,b'\0'))
 for y in range(1024):
  a=math.radians(15*(y//256));c=math.cos(a);s=math.sin(a)
  array.array('H',(round(12000+5000*math.sin(phase*math.pi/4+2*math.pi*.1*(x//256+1)*(c*x+s*y))) for x in range(1024))).tofile(f)
