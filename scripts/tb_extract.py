import struct
from pathlib import Path
def varint(b,i):
    v=0;s=0
    while True:
        x=b[i];i+=1;v|=(x&127)<<s
        if x<128:return v,i
        s+=7
def fields(b):
    i=0
    while i<len(b):
        k,i=varint(b,i);n,t=k>>3,k&7
        if t==0:v,i=varint(b,i)
        elif t==1:v=b[i:i+8];i+=8
        elif t==2:l,i=varint(b,i);v=b[i:i+l];i+=l
        elif t==5:v=b[i:i+4];i+=4
        else:raise ValueError(t)
        yield n,t,v
def read_scalars(buf,tag=b'Train/mean_reward'):
    i=0
    while i+16<=len(buf):
        l=struct.unpack_from('<Q',buf,i)[0]
        if i+16+l>len(buf): raise ValueError('tfrecord incomplete')
        event=list(fields(buf[i+12:i+12+l]));i+=16+l
        step=next((v for n,t,v in event if n==2),0)
        time=next((struct.unpack('<d',v)[0] for n,t,v in event if n==1),0)
        for n,t,v in event:
            if n!=5:continue
            for j,t2,val in fields(v):
                if j!=1:continue
                sv=list(fields(val))
                if not any(n2==1 and a==tag for n2,t3,a in sv):continue
                for n2,t3,a in sv:
                    if n2==2 and t3==5:yield step,struct.unpack('<f',a)[0],time
