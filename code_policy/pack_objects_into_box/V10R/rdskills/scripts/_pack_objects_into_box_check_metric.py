"""基于已标定相机的独立轮廓测量。返回空值表示证据不足。"""
import math
import cv2
import numpy as np


def clean_polygon(detections, noun):
    entries = [r for r in detections if r[0] == noun]
    if len(entries) != 1:
        return None
    _, _, kept, cut, polygon = entries[0]
    if cut or kept < .9 or len(polygon) < 3:  # [src:hand-set] 遮挡超过一成时轮廓重心可能偏移
        return None
    return np.asarray(polygon, np.float32) + .5


def metric_position(images, triangulate):
    poses, pixels, rays, polygons = [], [], [], []
    for cam, polygon in images:
        moments = cv2.moments(polygon.astype(np.float32))
        if moments['m00'] <= 0:
            continue
        pixel = np.array([moments['m10'], moments['m01']]) / moments['m00']
        polygons.append(polygon)
        poses.append(cam)
        pixels.append(pixel)
        rays.append(cam.rays(*pixel))
    if len(poses) < 2:
        return None
    angles = np.linalg.norm(np.cross(np.asarray(rays)[:, None], rays), axis=-1)
    if angles.max() < math.sin(math.radians(15)):  # [src:hand-set] 近乎平行的观测不能约束距离
        return None
    try:
        point, error = triangulate(poses, pixels)
        # 图像面积的重心受到透视加权。用初步高度把轮廓变成米制，再投回各相机求交。
        corrected = []
        for cam, polygon in zip(poses, polygons):
            plane = cam.to_plane(polygon[:,0], polygon[:,1], point[2])[:, :2]
            if not np.isfinite(plane).all():
                return None
            origin = plane.mean(axis=0)
            moments = cv2.moments((1000*(plane-origin)).astype(np.float32))
            if moments['m00'] <= 0:
                return None
            xy = origin + np.array([moments['m10'],moments['m01']]) / (1000*moments['m00'])
            u,v,depth = cam.project(np.r_[xy,point[2]])
            if depth <= 0:
                return None
            corrected.append((u,v))
        point, error = triangulate(poses, corrected)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(point).all() or error > .008:  # [src:hand-set] 各个轮廓重心射线需近似交会
        return None
    for cam, ray in zip(poses, rays):
        if (point - cam.pos) @ ray <= 0:
            return None
    return point, error


def relative_axis(images, point, box_yaw):
    angles = []
    for cam, polygon in images:
        plane = cam.to_plane(polygon[:, 0], polygon[:, 1], point[2])[:, :2]
        if not np.isfinite(plane).all():
            continue
        moments = cv2.moments((1000 * (plane - point[:2])).astype(np.float32))
        spread = [[moments['mu20'], moments['mu11']], [moments['mu11'], moments['mu02']]]
        values, directions = np.linalg.eigh(spread)
        if values[0] <= 0 or values[1] / values[0] < 2.25:  # [src:hand-set] 长短轴尺度比至少 1.5 才定方向
            continue
        v = directions[:, 1]
        angles.append(math.atan2(v[1], v[0]) - box_yaw)
    if len(angles) < 2:
        return None
    diff = np.asarray(angles)[:, None] - angles
    if np.max(np.abs((diff + np.pi/2) % np.pi - np.pi/2)) > math.radians(15):  # [src:hand-set] 不同视角方向要一致
        return None
    return abs(float(np.angle(np.mean(np.exp(2j * np.asarray(angles)))) / 2))


def inside(point, box_xy, yaw, sizes, table_z, height, rms):
    co, si = math.cos(yaw), math.sin(yaw)
    local = (point[:2] - box_xy) @ np.array([[co, -si], [si, co]])
    space = np.asarray(sizes[:2]) - np.abs(local)
    margin = max(.01, 2*rms)  # [src:hand-set] 盒壁与轮廓重心定位的保守余量
    high = table_z + sizes[2] + height
    if space.min() < -margin or point[2] < table_z - margin or point[2] > high + margin:
        return False
    if space.min() > margin and table_z <= point[2] <= high - margin:
        return True
    return None
