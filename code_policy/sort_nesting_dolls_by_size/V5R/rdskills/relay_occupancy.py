"""Only serialize two nearby relay spots when a measured member can enter the other hand's beam envelope."""
from math import hypot
import numpy as np


def dependencies(steps,rs,hs,zts,finger_length,beam_half,margin):
    relays=[]
    for s in steps:
        if s.kind!='stage':
            continue
        leave=next((later for later in steps[s.i+1:] if later.k==s.k),None)
        if leave is not None:
            relays.append((s,leave))
    for i,(first,leave) in enumerate(relays):
        for second,_ in relays[i+1:]:
            if first.k==second.k or leave.i>=second.i:
                continue
            distance=np.linalg.norm(first.dst-second.dst)
            # [src:model] 阶段起落要过横梁。相邻已测成员只有到达横梁高度且进入其旋转外接圆时，两中转位才共用空间。
            radius=hypot(*beam_half)+margin
            vulnerable=any(hs[b]+margin>=zts[a]+finger_length and distance<radius+rs[b]
                           for a,b in ((first.k,second.k),(second.k,first.k)))
            if vulnerable and leave.i not in second.deps:
                yield leave.i,second.i
