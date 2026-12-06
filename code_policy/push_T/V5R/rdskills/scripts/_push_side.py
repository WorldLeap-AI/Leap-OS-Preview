"""Use the long exterior cheek of a closed finger as a planar pusher."""
import functools
import math
import numpy as np
import torch
from .. import calib, push as PU
from ..motion import densify


@functools.lru_cache(maxsize=1)
def table():
    return calib.closed_cheek_table()


def profiles(height_mm):
    rows=table()[0]
    return [(r[2],r[3:12].reshape(3,3),r[12:14],r[14:16],r[16:18],r[18]) for r in rows[rows[:,0]==height_mm]]


def real_support(height_mm,index):
    rows=table()[1]
    return rows[(rows[:,0]==height_mm)&(rows[:,1]==index),2:]


def options(shape,delta,height):
    """Require visible object points on the supporting plane on both sides of its centroid and actual finger material opposite both."""
    from .. import planar as PL
    edges,c=PL.hull_edges(shape)
    points=shape.points()-c
    distance=float(np.linalg.norm(delta))
    key=math.floor(height*1000)
    profiles_for_height=profiles(key)
    candidates=[]
    for edge in edges:
        normal=np.asarray(edge.n_in)
        forward=float(normal@delta)
        if forward<.70*distance:continue  # [src:hand-set] choose supporting lines making progress
        depth=points@normal
        front=depth.min()
        near=points[depth<=front+2*shape.res]
        for index,(length,R,local_n,local_t,mid,zmin) in enumerate(profiles_for_height):
            if not len(near):continue
            angle=math.atan2(normal[1],normal[0])-math.atan2(local_n[1],local_n[0])
            cs,sn=math.cos(angle),math.sin(angle)
            yaw=np.array([[cs,-sn,0],[sn,cs,0],[0,0,1.]])
            tangent=yaw[:2,:2]@local_t
            us=near@tangent
            for offset in (0.,-.2*length,.2*length):  # [src:model] move the supported segment over the measured outline
                both=np.zeros(len(us),bool)
                for lo,hi in real_support(key,index):
                    both|=(us>=lo+offset)&(us<=hi+offset)
                if not both.any():continue
                spread=min(-us[both].min(),us[both].max())
                if spread<calib.FINGER_THICK:continue  # [src:model] support the load across the full thickness on either side
                centre=c+front*normal+offset*tangent
                tcp=centre-yaw[:2,:2]@mid
                xy=np.r_[tcp,calib.TABLE_Z+PU.TIP_CLEAR-zmin]
                travel=delta-forward*normal
                # [src:hand-set] keep tangential travel shallow so both supported contacts can stick.
                travel*=min(1.,math.tan(math.radians(8))*forward/max(np.linalg.norm(travel),shape.res))
                move=forward*normal+travel
                candidates.append((forward*min(1.,spread/calib.FINGER_THICK),xy,torch.tensor(yaw@R,dtype=torch.float32),centre,normal,move,float(spread)))
    return sorted(candidates,key=lambda item:-item[0])


def plan(arms,qnow,shape,delta,height,exterior):
    centre=shape.centroid()
    arms_order=(int(centre[0]>0),int(centre[0]<=0))
    for _,tcp,R,contact,normal,move,spread in options(shape,delta,height):
        axis=np.r_[normal,0.]
        lead=max(calib.FINGER_THICK,height)
        hover=max(2*height,2*calib.PAD_H)
        lead=max(lead,float(contact@normal-np.min(exterior@normal))+calib.FINGER_THICK)  # [src:measured] descend outside all observed material
        p0=tcp-axis*lead
        up=np.array([0.,0.,hover])
        dis=np.r_[move,0.]
        amount=float(np.linalg.norm(move))
        # [src:hand-set] use short Cartesian increments on contact and verify both the approach and withdrawal.
        down=[(p0+up*(1-k/4),R) for k in range(1,5)]
        n=math.ceil(lead/.004)
        seg=[(p0+lead*axis*k/n,R) for k in range(1,n+1)]
        n=math.ceil(amount/.005)
        seg.extend((tcp+dis*k/n,R) for k in range(1,n+1))
        seg.extend([(tcp+dis,R)]*3)
        rise=[(tcp+dis+up*k/4,R) for k in range(1,5)]
        for arm in arms_order:
            qa,ok=arms.solve(arm,torch.as_tensor(p0+up,dtype=torch.float32),R,qnow[arm])
            if not ok:continue
            qs=PU._follow(arms,arm,qa,down+seg+rise)
            if qs is None:continue
            q_down=qs[:len(down)]
            q_push=qs[len(down):len(down)+len(seg)]
            down_frames=densify(qa,q_down,.085)
            push_frames=densify(q_down[-1],q_push,.085)
            frames=down_frames+push_frames+densify(q_push[-1],qs[len(down)+len(seg):],.085)  # [src:hand-set] conservative angular speed during contact
            if not bool(arms.clear(arm,torch.stack(frames),half=0.,table_margin=-PU.TIP_CLEAR).all()):continue
            if not arms.path_clear(arm,qnow[arm],qa,half=0.,table_margin=-PU.TIP_CLEAR):continue
            return PU.Stroke("translate",arm,qa,frames,len(down_frames),len(push_frames),0.,contact,move/amount,amount,
                             math.atan2(normal[1],normal[0]),False,{"side_support":spread,"leading_offset":float((contact-tcp[:2])@(move/amount)),"pivot":centre.tolist()})
    return None
