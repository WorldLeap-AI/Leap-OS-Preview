"""投递、已看到在箱内、朝向已确认和需要补救分别记账。"""
from .. import skills as S
from . import _pack_objects_into_box_lib as P, _pack_objects_into_box_par as PAR
import numpy as np
from . import _pack_objects_into_box_check_live as vision
from . import _pack_objects_into_box_check_views as views


def sighting(ctx,things):
    # Each new unobstructed table observation can reveal a noun missing from the initial inventory.
    from collections import Counter
    current=Counter(f.info.get("kind",f.prompt) for f in things)
    previous=Counter(ctx.mem.get("pack_inventory",[]))
    ctx.mem["pack_inventory"]=list((previous | current).elements())


def certify_release(ctx,box,kind,est,front,foot,want,done,finfo):
    record=vision.new_receipt(ctx,kind,est,front,foot)
    frames=yield from vision.capture(ctx,[kind],(None,0,1),parts=True)
    yield from vision.assess(ctx,[record],frames,box,want)
    if record["state"]=="confirmed":
        ctx.result["release_attempts"]=ctx.mem.get("pack_release_count",0)
        return "placed"
    return "release observed" if record['state']=="inside only" else "release pending"


def full_account(ctx,records):
    from collections import Counter
    inventory=Counter(ctx.mem.get('pack_inventory',[]))
    placed=Counter(r['kind'] for r in records if r['state']=='confirmed')
    # Multiple similarly named objects require separate evidence that distinguishes their locations.
    if not inventory or not all(r['state']=='confirmed' for r in records):
        return False
    return all(placed[n]>=count and count==1 for n,count in inventory.items()) and all(c==1 for c in placed.values())


def focus_on(box,record,table):
    if record.get('pose') is not None and 'xy' in record['pose']:
        xy=record['pose']['xy']
    else:
        s0,s1,t0,t1,_=record['foot']
        xy=box.env((s0+s1)/2,(t0+t1)/2)
    return record['kind'],np.r_[xy,table+min(box.wall_h,record['foot'][4])]


def final_check(ctx,box,want):
    records=ctx.mem.get('pack_receipts',[])
    if not S.at_home(ctx):
        yield from S.go_home(ctx)
    if not records:
        return None,'cannot yet identify a delivered object from the parked table view'

    names=sorted({r['kind'] for r in records})
    frames=yield from vision.capture(ctx,names,(None,0,1),parts=True)
    yield from vision.assess(ctx,records,frames,box,want)
    if full_account(ctx,records):
        return True,'deliveries seen'
    # The first quiet view is taken with both hands parked. A further look uses a different optical pose.
    attempt=ctx.mem.get('pack_release_count',0)
    if ctx.mem.get('first_quiet_view')!=attempt:
        ctx.mem['first_quiet_view']=attempt
        return None,'awaiting an independent view from another angle'
    # Look at a suspect record first. If only occlusions remain, cycle through them.
    waiting=[r for r in records if r['state']!='confirmed']
    if not waiting:
        pending=[n for n in ctx.mem.get('pack_inventory',[]) if n not in {r['kind'] for r in records}]
        if pending:
            visible=yield from S.see(ctx,pending,threshold=.3,max_area=40000)  # [src:hand-set] normal recognition setting
            for f in visible:
                es=yield from S.estimate_all(ctx,[f],prompts=[f.prompt],use_wrists=True)
                if not es or not es[0].ok or len(es[0].views)<2:
                    continue
                est=es[0]
                bounds=np.asarray([box.length,box.width])*.5+.5*np.hypot(*est.size)
                if np.any(np.abs(box.frame(est.centre))>bounds):
                    f.info['kind']=f.prompt
                    return False,{'outside observation':f}
        if not S.at_home(ctx):
            yield from S.go_home(ctx)
        return None,'some objects from the table view remain unaccounted for'
    targets=sorted(waiting,key=lambda r:(r['state'] not in ('wrong heading','outside'),r.get('looks',0)))
    reference=parked_crop(ctx,box)
    close=[]
    def collect(c,b,phase,arms):
        captured=yield from vision.capture(c,names,arms,parts=True)
        close.extend(captured)
    for record in targets:
        record['looks']=record.get('looks',0)+1
        focus=focus_on(box,record,P.TZ)
        yield from views.look_pair(ctx,box,names,collect,record['looks'],focus=focus)
        if not S.at_home(ctx):
            yield from S.go_home(ctx)
        yield from ctx.steps(2) # [src:hand-set] compare independent stationary frames from the same parked pose
        if not unchanged(reference,parked_crop(ctx,box)):
            ctx.note("placement witness: scene changed while looking")
            return None,'reacquire the scene after the hands clear'
        if not close:
            continue
        yield from vision.assess(ctx,records,frames+close,box,want)
        if full_account(ctx,records):
            return True,'deliveries seen'
        for candidate in records:
            pose=candidate['pose'];state=candidate['state']
            if state=='outside':
                return False,candidate
            if state!='wrong heading' or not pose or not pose.get('unique'):
                continue
            cameras=[]
            for cam,raw in close:  # [src:hand-set] distinct optical centres: > 1.5 cm apart
                if vision.metric.clean_polygon(raw,candidate['kind']) is not None and all(np.linalg.norm(cam.pos-c)>.015 for c in cameras):
                    cameras.append(cam.pos)
            if len(cameras)>=2:
                return False,candidate
    return None,'shape or location still concealed'


def parked_crop(ctx,box):
    """Same fixed camera and parked arms, over the measured container and rim."""
    u,v,d=ctx.head.project(box.points)
    if not len(d) or np.any(d<=0):
        return None
    rgb=ctx.rgb('cam_head')
    # [src:calib] one pixel of rounding on each edge of the measured outline
    x0=max(0,int(np.floor(u.min()))-1);x1=min(rgb.shape[1],int(np.ceil(u.max()))+2)
    y0=max(0,int(np.floor(v.min()))-1);y1=min(rgb.shape[0],int(np.ceil(v.max()))+2)
    if x0>=x1 or y0>=y1:
        return None
    return np.array(rgb[y0:y1,x0:x1,:3],copy=True)


def unchanged(a,b):
    if a is None or b is None or a.shape!=b.shape:
        return False
    # (o_pack) do not merge inspections if something in the box view moved while the hands looked. A moved thing changes a solid
    # patch of the image; single pixels and thin edges differ between two renders of the same still scene (V9R: in 11 of 100
    # held-out episodes the old per-8x8-patch test, > 4 pixels changed by > 10, never passed and the check looked again until the
    # episode ended, each with one thing in the box turned wrong). [src:hand-set] a pixel changed: > 25 in a channel; a change counts
    # when, after an opening with a 3x3 square (isolated pixels and one-pixel edges removed), a connected patch of > 40 pixels remains
    # (about 1.5 x 1.5 cm of the box region seen from the head camera at 2-3 mm a pixel).
    import cv2
    change=(np.abs(a.astype(np.float32)-b.astype(np.float32)).max(axis=2)>25).astype(np.uint8)
    change=cv2.morphologyEx(change,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,_,stats,_=cv2.connectedComponentsWithStats(change,connectivity=8)
    return not any(int(stats[i,cv2.CC_STAT_AREA])>40 for i in range(1,n))
