"""Final colour pass on the packed head textures: whiter eyes, head 4 matched to head 3. Keeps originals in work/."""
from PIL import Image
import numpy as np
import os; D=os.path.join(os.path.dirname(__file__),'../../assets/tex/')
def skin(a): return (a[...,0]>a[...,1]*1.18)&(a[...,0]>45)&(a[...,1]>a[...,2]*.95)
ref=np.asarray(Image.open(D+'head3_c.webp').convert('RGB')).astype(float);m3=np.median(ref[skin(ref)],0)
import shutil,os
for i in range(6):
    f=D+f'head{i}_c.webp';b=f'work/head{i}_c.orig.webp'
    if not os.path.exists(b): shutil.copy(f,b)
    a=np.asarray(Image.open(b).convert('RGB')).astype(float)
    y0,x0,x1=0,int(1024*.785),1024
    e=a[:210,x0:x1];g=e.mean(-1,keepdims=True);sat=(e.max(-1,keepdims=True)-e.min(-1,keepdims=True));e2=np.where((sat>25)&(g<150),g*np.array([1.12,.92,.78])*.9+e*.12,e);a[:210,x0:x1]=e2
    if i==4:
        s=skin(a)[...,None];k=m3*np.array([.97,.98,1.0])/np.median(a[skin(a)],0);print(k,m3);a=np.where(s,np.clip(a*k,0,255),a)
    Image.fromarray(np.clip(a,0,255).astype('uint8')).save(f,quality=92)
