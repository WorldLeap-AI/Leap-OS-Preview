"""从通用视觉编码器的局部特征取相互匹配的图块，验证照片与传送带实物的空间对应。"""
import numpy as np,cv2,torch
from . import _pick_from_conveyor_by_image_see as appearance

@torch.no_grad()
def describe(rgb,mask):
    y,x=np.where(mask)
    if len(x)<16:return None
    mid=np.array([(x.min()+x.max())*.5,(y.min()+y.max())*.5])
    half=int(np.ceil(.65*max(np.ptp(x),np.ptp(y))))+2
    x0,y0=np.rint(mid-half).astype(int);a,b=max(0,x0),max(0,y0)
    A,B=min(rgb.shape[1],x0+2*half),min(rgb.shape[0],y0+2*half)
    if a>=A or b>=B:return None
    ma=np.zeros((2*half,2*half),np.uint8);im=np.full((2*half,2*half,3),128,np.uint8)
    sel=np.s_[b-y0:B-y0,a-x0:A-x0]
    ma[sel]=mask[b:B,a:A]
    im[sel]=np.where(mask[b:B,a:A,None],rgb[b:B,a:A],128)
    img=cv2.resize(im,(224,224),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255.
    tensor=torch.from_numpy(((img-appearance.MEAN)/appearance.STD).transpose(2,0,1)[None])
    model=appearance._dino()
    with appearance._DINO["lock"]:
        f=model(pixel_values=tensor.to(appearance._DINO['dev'],appearance._DINO['dtype'])).feature_maps[-1][0].float()
    if f.dim()==3:f=f.permute(1,2,0)
    else:
        side=int(round(np.sqrt(len(f)-1)));f=f[1:].reshape(side,side,-1)
    H,W=f.shape[:2]
    vis=cv2.resize(ma.astype(float),(W,H),interpolation=cv2.INTER_AREA)>.5
    vv,uu=np.where(vis)
    if len(vv)<4:return None
    feats=f.cpu().numpy()[vv,uu]
    feats/=np.maximum(np.linalg.norm(feats,axis=1,keepdims=True),1e-7)
    return np.column_stack((uu,vv)).astype(np.float32),feats

def match(ref,obj):
    if ref is None or obj is None:return None
    P,A=ref;Q,B=obj;S=A@B.T
    j=S.argmax(1);i=np.arange(len(P))
    mutual=S.argmax(0)[j]==i
    # 局部相似度也须高于同件上其余图块；高分但到处一样的面不能提供局部身份依据。
    discriminative=S[i,j]-np.quantile(S,.8,axis=1)
    src=np.where(mutual&(discriminative>.035))[0]
    if len(src)<4:return (len(src),0,0.,0.)
    mat,use=cv2.estimateAffinePartial2D(P[src],Q[j[src]],method=cv2.RANSAC,ransacReprojThreshold=1.6,maxIters=1000)
    if mat is None or use is None:return (len(src),0,0.,0.)
    chosen=src[use[:,0].astype(bool)];pair=j[chosen]
    def spread(p,coverage):
        if len(p)<3:return 0.
        return cv2.contourArea(cv2.convexHull(p))/max(1.,cv2.contourArea(cv2.convexHull(coverage)))
    cover=min(spread(P[chosen],P),spread(Q[pair],Q))
    return len(src),len(chosen),round(cover,3),round(float(np.median(S[chosen,pair])),3)


def certificate(frames):
    verdict=[]
    for sample in frames:
        rows=[r for r in sample if r['whole'] and r['local'] and r['local'][1]>=4 and r['local'][2]>=.12]
        if not rows:return None
        verdict.append(max(rows,key=lambda r:r['local'][1]*r['local'][2])['up'])
    return verdict[0] if len(verdict)>=2 and len(set(verdict))==1 else None

def within(rows,up,wait):
    if up is None or not rows:return None
    contender=next((r for r in rows if r['up']==up),None)
    if contender is None:return None
    if contender['s']+2*wait<max(r['s'] for r in rows):return None
    return contender

def observations(photo,reference,rgb,detections,ids):
    if reference is None:
        reference=describe(photo.crop,photo.product)
    rows=[]
    for det,identity in zip(detections,ids):
        if det['border']:continue
        v,V,u,U=det['box']
        features=describe(rgb[v:V,u:U],det['mask'])
        rows.append(dict(up=identity,whole=True,local=match(reference,features)))
    return reference,rows
