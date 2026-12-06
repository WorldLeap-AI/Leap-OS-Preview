"""在桌面中转的末端姿势，用指身尺寸检查桌面，用原生全臂检查箱壁、机架及其余部位。"""
import torch
from .. import calib

# [src:calib] Maximum half-width of the finger across its closing plane in grasp.finger_points.
FINGER_HALF_WIDTH = .011

def lowest_finger(p, R):
    # [src:calib] Full-open finger envelope through the entire approach axis, including both outside faces.
    rz=R[...,2,:]
    low=torch.minimum(rz[...,0]*calib.TIP,rz[...,0]*(calib.TIP-calib.FINGER_LEN))
    return p[...,2]+low-rz[...,1].abs()*(calib.OPEN_GAP/2+calib.FINGER_THICK)-rz[...,2].abs()*FINGER_HALF_WIDTH

def table_release(arms, arm, q, walls):
    qs=q.reshape(1,-1)
    # [src:hand-set] Keep the original 6 mm obstacle clearance and 10 mm table clearance for all non-finger body spheres.
    # The calibrated finger envelope performs a stricter physical surface test where the tip spheres extend below the finger ends.
    if not bool(arms.clear(arm,qs,table_margin=-calib.FINGER_LEN,obstacles=walls,obstacle_margin=.006,half=calib.OPEN_GAP/2).all()):
        return False
    xyz,radii=arms.body(arm,qs)
    if not bool((xyz[:,4:,2]-radii[None,4:]>calib.TABLE_Z+.010).all()):
        return False
    p,R,_=arms.fk_batch(arm,qs)
    # [src:hand-set] As in the table placement plan, reserve 3 mm between the physical fingertips and the calibrated tabletop.
    return bool((lowest_finger(p,R)>=calib.TABLE_Z+.003).all())

