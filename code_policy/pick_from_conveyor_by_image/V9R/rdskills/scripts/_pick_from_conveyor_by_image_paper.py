"""用同一扫描行两侧的纸面颜色和实测噪声，恢复与旧前景连通的低对比区域。"""
import cv2
import numpy as np

def recover(rgb, old, up):
    old=np.asarray(old,dtype=bool)
    comps=cv2.connectedComponentsWithStats(old.astype('uint8'),8)[2][1:,4]
    # [src:hand-set] 忽略小于旧前景百分之一的碎屑，至少两片才尝试补全。
    if sum(comps>=.01*old.sum())<2:
        return old,False
    # 原图的一个采样点只用一次，避免把六倍插值带来的相关纹理当独立观测。
    h,w=rgb.shape[:2]
    small=cv2.resize(rgb,(max(1,w//up),max(1,h//up)),interpolation=cv2.INTER_AREA).astype(float)
    ny,nx=small.shape[:2]
    # [src:hand-set] 小图需能放下两侧样带和中间物体。
    if min(nx,ny)<12:return old,False
    seed=cv2.resize(old.astype('uint8')*255,(nx,ny),interpolation=cv2.INTER_AREA)>127
    # 跳过纸边，每行两侧各取一小条来校正纸张明暗渐变。
    # [src:hand-set] 边缘留两像素，每侧取八分之一宽，至少三个像素。
    strip=max(3,nx//8);left=small[:,2:2+strip];right=small[:,-2-strip:-2]
    a,b=np.median(left,axis=1),np.median(right,axis=1)
    u=(np.arange(nx)-(2+(strip-1)/2))/(nx-1-2*(2+(strip-1)/2))
    ref=a[:,None,:]*(1-u[None,:,None])+b[:,None,:]*u[None,:,None]
    dist=np.linalg.norm(small-ref,axis=2)
    noise=np.concatenate((dist[:,2:2+strip],dist[:,-2-strip:-2]),axis=1)
    # [src:hand-set] 取侧带逐行噪声的百分之九十九分位。
    thresh=np.quantile(noise,.99,axis=1)+np.sqrt(3)  # [src:model] 三个8位颜色通道各留一个量化级
    signal=np.uint8((dist>thresh[:,None])|seed)
    signal[:2]=0;signal[-2:]=0;signal[:,:2]=0;signal[:,-2:]=0
    n,lab,stats,_=cv2.connectedComponentsWithStats(signal,8)
    if n<=1:return old,False
    pairs=[(int(np.count_nonzero((lab==j)&seed)),j) for j in range(1,n)]
    count,j=max(pairs)
    # [src:hand-set] 新连通域须容纳旧前景至少八成，且提供额外面积。
    if count<.8*seed.sum() or stats[j,4]<=seed.sum():return old,False
    out=cv2.resize((lab==j).astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
    # [src:hand-set] 覆盖整图八成五以上时舍弃疑似纸张背景。
    if out.mean()>.85:return old,False
    return out,True


def corroborated(seg, rgb, prior, revised):
    """用原始照片上独立的语义分割核对弱对比前景，类别来自图像，不由任务元数据给出。"""
    if seg is None:
        return False
    # [src:common-sense] 本任务的照片中可直接看到的日常物品名称，无法肯定时保留原描述。
    nouns = ("remote control", "toy car", "vegetable peeler", "toy animal", "human figurine", "cup", "donut")
    # [src:hand-set] 宽松收集至少十六像素的提议，后续独立筛选。
    results = seg.many(rgb, list(nouns), threshold=.1, min_area=16)
    supported = set()
    for noun, (scores, masks) in results.items():
        for score, mask in zip(scores, masks):
            # [src:hand-set] 两种分割的交并比过半，并覆盖旧前景的主要部分。
            # [src:hand-set] 分割得分和对旧前景覆盖均须过半。
            if score >= .5 and np.count_nonzero(mask & prior) >= .5 * prior.sum():
                union = np.count_nonzero(mask | revised)
                if union and np.count_nonzero(mask & revised) >= .5 * union:
                    supported.add(noun)
    return len(supported) == 1
