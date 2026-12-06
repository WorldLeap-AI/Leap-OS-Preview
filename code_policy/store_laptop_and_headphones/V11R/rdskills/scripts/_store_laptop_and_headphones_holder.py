"""Confirm the whole headphone stand around a separately recognized upright in two calibrated images."""
import cv2
import numpy as np

from .. import calib, seg
from ..cameras import triangulate
# [src:instruction] Identify the physical upright independently of the name for the whole holder.
POST = "headphone stand supporting post"

def background(head, top, panels):
    cam, rgb, hidden = head
    wcam, wrgb, whidden = top
    # Restrict to the images' common tabletop area near the measured object, outside the robot and its named panel.
    stride = 3
    y, x = np.mgrid[3 : cam.H - 3 : stride, 3 : cam.W - 3 : stride]
    xyz = cam.to_plane(x + 0.5, y + 0.5, calib.TABLE_Z)
    valid = np.isfinite(xyz).all(axis=2) & ~hidden[y, x] & ~panels[0][y, x]
    xyz = np.nan_to_num(xyz)
    u, v, d = wcam.project(xyz)
    ok = (d > 0) & (u >= 2) & (u < wcam.W - 2) & (v >= 2) & (v < wcam.H - 2) & valid
    safe = np.nonzero(ok)
    ix = u[safe].astype(int)
    iy = v[safe].astype(int)
    ok[safe] &= ~(whidden[iy, ix] | panels[1][iy, ix])
    ok = cv2.erode(ok.astype("uint8"), np.ones((3, 3), np.uint8)).astype(bool)
    if ok.sum() < 50:
        return []
    uu = np.where(ok, u - 0.5, -1).astype("float32")
    vv = np.where(ok, v - 0.5, -1).astype("float32")
    b = cv2.remap(cv2.GaussianBlur(wrgb, (5, 5), 1.0), uu, vv, cv2.INTER_LINEAR).astype(
        float
    )
    a = rgb[y, x].astype(float)
    out = []

    def score(aa, bb):
        aa = aa - aa.mean(0)
        bb = bb - bb.mean(0)
        sa = np.linalg.norm(aa, axis=0)
        sb = np.linalg.norm(bb, axis=0)
        valid = (sa > 5 * np.sqrt(len(aa))) & (sb > 5 * np.sqrt(len(aa)))
        if valid.any():
            return float(((aa * bb).sum(0)[valid] / (sa * sb)[valid]).mean())

    for j in range(0, len(y) - 6, 6):
        for i in range(0, x.shape[1] - 6, 6):
            sl = np.s_[j : j + 6, i : i + 6]
            keep = ok[sl]
            if keep.sum() < 32:
                continue
            good = score(a[sl][keep], b[sl][keep])
            if good is None:
                continue
            alt = []
            for dj, di in ((-6, 0), (6, 0), (0, -6), (0, 6)):
                jj, ii = j + dj, i + di
                if jj < 0 or ii < 0 or jj + 6 > ok.shape[0] or ii + 6 > ok.shape[1]:
                    continue
                shifted = np.s_[jj : jj + 6, ii : ii + 6]
                vis = keep & ok[shifted]
                if vis.sum() < 24:
                    continue
                other = score(a[sl][vis], b[shifted][vis])
                if other is not None:
                    alt.append(other)
            if len(alt) >= 2:
                out.append(
                    (good, int(x[j, i]), int(y[j, i]), float(np.median(alt)), max(alt))
                )
    return out

def axis_pixels(mask):
    y, x = np.nonzero(mask)
    low, high = y.min(), y.max()
    # [src:hand-set] Sample the centre of consecutive visible cross-sections, away from the two end boundaries.
    if high - low < 8:
        return None
    rows = np.unique(
        np.linspace(low + 0.06 * (high - low), high - 0.06 * (high - low), 13).astype(
            int
        )
    )
    points, widths = [], []
    for row in rows:
        cols = np.flatnonzero(mask[row])
        if not len(cols):
            return None
        points.append((float(np.median(cols)) + 0.5, row + 0.5))
        widths.append(cols[-1] - cols[0] + 1)
    points = np.asarray(points)
    widths = np.asarray(widths)
    # [src:hand-set] Reject a curved outline or a segmentation extending from the upright onto its foot.
    if widths.max() > 1.7 * np.median(widths) or widths.min() < 0.55 * np.median(
        widths
    ):
        return None
    line = np.polyfit(points[:, 1], points[:, 0], 1)
    if max(abs(np.polyval(line, points[:, 1]) - points[:, 0])) > max(
        2.0, 0.20 * np.median(widths)
    ):
        return None
    return points[[0, len(points) // 2, -1]]

def post_pair(head, wrist, a, b):
    cam, wcam = head[0], wrist[0]
    out = [triangulate((cam, wcam), (x, y)) for x, y in zip(a[1], b[1])]
    world = np.stack([p for p, _ in out])
    # [src:calib] The two cameras must see the same gravity-aligned post to within one finger thickness.
    if (
        max(d for _, d in out) > calib.FINGER_THICK / 2
        or np.linalg.norm(np.ptp(world[:, :2], axis=0)) > calib.FINGER_THICK
    ):
        return None
    if (
        world[0, 2] <= world[-1, 2]
        or world[-1, 2] < calib.TABLE_Z
        or any(c.project(world)[2].min() <= 0 for c in (cam, wcam))
    ):
        return None
    return world

# [src:instruction] Read the named object and its headband support as a whole.
NAMES = ("headphone stand", "headphone holder", "headphone stand with a curved headband rest")


def rods(view):
    cam, rgb, hidden = view
    scores, masks = seg.segmenter().many(rgb, [POST], .1, 30)[POST]
    result = []
    for score, mask in zip(scores, masks):
        # [src:hand-set] An independent full-frame post detection must be confident and mostly visible.
        if score < .5 or hidden[mask].mean() > .5:
            continue
        mask = mask & ~hidden
        axis = axis_pixels(mask)
        if axis is not None:
            result.append((float(score), axis, mask))
    return result


def crop_names(view, post, scale):
    cam, rgb, hidden = view
    x, y, width, height = cv2.boundingRect(post.astype("uint8"))
    # [src:measured] Centre the new view on the seen post, leaving its length around each side for the rest and foot.
    side = scale * max(width, height)
    cx, cy = x + width / 2, y + height / 2
    x0, x1 = max(0, int(cx-side/2)), min(cam.W, int(cx+side/2)+1)
    y0, y1 = max(0, int(cy-side/2)), min(cam.H, int(cy+side/2)+1)
    # [src:hand-set] Keep proposals for geometric verification. The stronger of the paired detections must pass a separate gate.
    proposed = seg.segmenter().many(rgb[y0:y1,x0:x1].copy(), list(NAMES), .16, 25)
    found = {}
    for word in NAMES:
        found[word] = []
        for score, local in zip(*proposed[word]):
            full = np.zeros_like(hidden)
            full[y0:y1,x0:x1] = local
            if full.sum() >= 30 and hidden[full].mean() <= .5:
                found[word].append((float(score), full & ~hidden))
    return found


def covers(post, mask):
    # [src:common-sense] A whole stand includes the post, continues to a rest over it and to a foot underneath it.
    if (mask & post).sum() < .75 * post.sum():
        return False
    y = np.flatnonzero(post.any(axis=1))
    rows = np.flatnonzero(mask.any(axis=1))
    return rows[0] < y[0] and rows[-1] > y[-1]


def cross_sections(view, rod, mask, points):
    cam = view[0]
    x, y, depth = cam.project(points)
    # [src:measured] Compare the breadth on either side of the gravity line with the observed post's own breadth.
    rows = np.unique(rod[1][:,1].astype(int))
    widths = [np.ptp(np.flatnonzero(rod[2][row]))+1 for row in rows]
    span = max(2, int(np.ceil(np.median(widths))))
    passed = np.zeros(len(points),dtype=bool)
    for i,(u,v,d) in enumerate(zip(x,y,depth)):
        if d<=0 or u<span or v<0 or u>=cam.W-span or v>=cam.H:
            continue
        ui,vi=int(u),int(v)
        passed[i]=mask[vi,ui-span:ui+span+1].all()
    return passed


def validates(head, wrist, a, b, hm, wm, world):
    if not covers(a[2],hm) or not covers(b[2],wm):
        return False
    low, high = world[-1,2], world[0,2]
    centre = world[:,:2].mean(axis=0)
    # [src:measured] Search vertically above the measured post for the crown, and down to the calibrated tabletop for the foot.
    # [src:calib] Sample at one quarter of a finger thickness. The crown search range scales with the post.
    step = calib.FINGER_THICK/4
    cap = np.arange(high+step,high+(high-low)/2,step)
    if not len(cap):
        return False
    points=np.column_stack((np.tile(centre,(len(cap),1)),cap))
    crown = cross_sections(head,a,hm,points) & cross_sections(wrist,b,wm,points)
    if not crown.any():
        return False
    # [src:common-sense] The post may be attached near one edge of the base. Look for a contiguous sector of
    # a horizontal foot, common to both views and wider than the post, centred at its projection onto the table.
    widths=[]
    for view,rod in ((head,a),(wrist,b)):
        pixels=np.flatnonzero(rod[2][int(rod[1][1,1])])
        widths.append(np.ptp(pixels)*view[0].project(world[1])[2]/view[0].K[0])
    # [src:hand-set] Test the centre and two concentric rings in 16 directions; a quarter turn forms a supporting sector.
    angles=np.arange(16)*2*np.pi/16
    unit=np.column_stack((np.cos(angles),np.sin(angles)))
    good=np.ones(len(unit),dtype=bool)
    for radius in (0,max(widths)/2,max(widths)):
        ground=np.column_stack((centre+radius*unit,np.full(len(unit),calib.TABLE_Z)))
        for view,mask in ((head,hm),(wrist,wm)):
            cam=view[0];x,y,d=cam.project(ground)
            visible=(d>0)&(x>=0)&(x<cam.W)&(y>=0)&(y<cam.H)
            good &= visible & mask[y.astype(int).clip(0,cam.H-1),x.astype(int).clip(0,cam.W-1)]
    if not any(np.roll(good,i)[:5].all() for i in range(len(good))):
        return False
    tiles=background(head,wrist,(hm,wm))
    # [src:measured] Existing stereo tabletop check, with the new support's foot surrounded by independent background matches.
    anchors=[(u,v) for s,u,v,_,shifted in tiles if s>=.7 and s>shifted]
    if len(anchors)<3:
        return False
    u,v,d=head[0].project(np.r_[centre,calib.TABLE_Z])
    hull=cv2.convexHull(np.asarray(anchors,np.float32))
    if d>0 and cv2.pointPolygonTest(hull,(float(u),float(v)),False)>=0:
        return points[np.flatnonzero(crown)[-1]]


def choose(head, wrist, a, b, left, right, world):
    for word in NAMES:
        for hs,hm in left.get(word,()):
            for ws,wm in right.get(word,()):
                # [src:hand-set] Require the same whole-object name in both views and one confident independent identification.
                if min(hs,ws)<.2 or max(hs,ws)<.5:
                    continue
                top = validates(head,wrist,a,b,hm,wm,world)
                if isinstance(top,np.ndarray):
                    return {"mask":hm, "score":min(hs,ws), "prompt":word, "area":int(hm.sum()),
                            "scores":{word:min(hs,ws)}, "h_mono":None, "observed_rest":top}, wm
