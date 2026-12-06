"""Check the palm and camera body against elevated objects measured in a head view."""
import math

import cv2
import numpy as np

from .. import calib


class PalmClearance:
    def __init__(self, camera, scene, height):
        table = np.asarray(calib.TABLE_XY)
        self.origin = table[:, 0]
        self.spacing = .004  # [src:calib] resolution of the coarse head-view height measurement
        nx, ny = np.ceil((table[:, 1]-self.origin)/self.spacing).astype(int)+1
        self.elevation = np.zeros((ny,nx),np.float32)
        corners = np.array([[0,0],[nx-1,0],[nx-1,ny-1],[0,ny-1]],np.float32)
        world = self.origin + self.spacing*corners

        def transform(level):
            u,v,_ = camera.project(np.column_stack((world,np.full(4,calib.TABLE_Z+level))))
            return cv2.getPerspectiveTransform(np.column_stack((u,v)).astype(np.float32),corners)

        table_view = transform(0.)
        for item in scene:
            coarse = item.coarse
            if coarse is None or not coarse.ok or coarse.height <= height + calib.FINGER_THICK:
                continue
            mask = cv2.erode(item.mask.astype(np.uint8),np.ones((3,3),np.uint8))  # [src:measured] exclude silhouette edge pixels
            bottom = cv2.warpPerspective(mask,table_view,(nx,ny),flags=cv2.INTER_NEAREST)
            top = cv2.warpPerspective(mask,transform(coarse.height),(nx,ny),flags=cv2.INTER_NEAREST)
            interior = (bottom & top).astype(bool)
            self.elevation[interior] = np.maximum(self.elevation[interior],coarse.height)

        iy,ix=np.nonzero(self.elevation)
        self.obstacles=self.origin+self.spacing*np.column_stack((ix,iy))

    def near_route(self, arms, centre, delta, radius):
        if not len(self.obstacles):return False
        squared=float(delta@delta)
        if squared<=self.spacing**2:return False
        at=np.clip(((self.obstacles-centre)@delta)/squared,0.,1.)
        offset=self.obstacles-centre-at[:,None]*delta
        reach=np.linalg.norm(arms.hand_pts.cpu().numpy()-[calib.TIP,0.,0.],axis=1)+arms.hand_rad.cpu().numpy()
        # [src:model] A raised object can affect the hand where it sweeps alongside the visible footprint.
        return bool(np.min(np.sum(offset*offset,axis=1))<=(float(reach.max())+radius)**2)

    def penetration(self, arms, arm, path):
        body, radii = arms.body(arm,path,half=0.)
        # [src:calib] Indices in the robot body model cover the closed-hand crossbeam, palm and camera.
        centres = body[:,4:len(arms.hand_pts)].cpu().numpy()
        radial = radii[4:len(arms.hand_pts)].cpu().numpy()
        diagonals = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])/math.sqrt(3.)
        shell = np.vstack((np.zeros(3),np.eye(3),-np.eye(3),diagonals))
        surface = centres[:,:,None,:] + .8*radial[None,:,None,None]*shell  # [src:model] test the interior of modelled material
        pix = np.rint((surface[:,:,:,:2]-self.origin)/self.spacing).astype(int)
        ix,iy = pix[...,0],pix[...,1]
        ny,nx = self.elevation.shape
        valid = (ix>=0)&(ix<nx)&(iy>=0)&(iy<ny)
        upper = self.elevation[iy.clip(0,ny-1),ix.clip(0,nx-1)]
        z = surface[...,2]-calib.TABLE_Z
        occupied = valid & (upper>0.) & (z>0.) & (z < upper-self.spacing)
        return occupied.sum(axis=(1,2))

    def clear(self, arms, arm, path):
        if not self.elevation.any():
            return True
        inside = self.penetration(arms,arm,path)>=2  # [src:measured] require neighbouring samples inside a measured obstacle
        return not np.any(inside[1:] & inside[:-1])
