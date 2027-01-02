"""以游戏坐标约束跨帧拼接。整秒中的偶数秒留作回放，仅用其余时刻建库。"""
from clean import NEW,FRAMES,cv,np,json,read,extract
from locate import MASK,shift
from collections import defaultdict


def holdout(k):
    return int(k.split('_')[-1])%48==0

def fit(keys,loc):
    refs={}
    poses={}
    for k in keys:
        f=read(FRAMES/(k+'.png'))
        xy,foot=loc[k]
        estimate=np.array(xy)*[20,-20]-foot if xy and foot else None
        q=extract(f)
        if q[1] is None:continue
        candidates=list(refs)[-2:]
        if estimate is not None:
            near=sorted(poses,key=lambda a:np.linalg.norm(poses[a]-estimate))
            candidates.extend(a for a in near[:3] if np.linalg.norm(poses[a]-estimate)<400)
        best=0
        result=None
        for a in dict.fromkeys(candidates):
            h=shift(q,refs[a],'SIFT')
            if not h:continue
            v,p=h
            pos=poses[a]+np.rint(v).astype(int)
            if estimate is not None and np.linalg.norm(estimate-pos)>36:continue
            if len(p)>max(11,best):
                best,result=len(p),pos
        if result is None and estimate is not None:
            # 坐标量化可产生约半格偏差。无视觉支持的首帧只作为局部参考。
            result=estimate
        if result is None:continue
        if any(np.linalg.norm(p-result)<38 for p in poses.values()):continue
        refs[k]=q
        poses[k]=result
    return poses,refs

def build(scene,keys,loc):
    poses,refs=fit(keys,loc)
    if not poses:return
    dest=NEW/scene
    dest.mkdir(exist_ok=True)
    # 无邻居的异常坐标不扩大地图边界
    if len(poses)>3:
        poses={k:p for k,p in poses.items() if sum(np.linalg.norm(p-q)<580 for q in poses.values())>=2}
    if not poses:return
    origin=np.min(list(poses.values()),axis=0)
    w,h=np.max(list(poses.values()),axis=0)-origin+[640,480]
    if w*h>80000000:raise ValueError((scene,w,h))
    canvas=np.zeros((h,w,3),np.uint8)
    scores=np.zeros((h,w),np.uint8)
    desc,xy=[],[]
    mask=MASK.copy()
    mask[151:304,265:382]=255
    mask[315:418,:265]=255
    mask[105:418,476:570]=255
    mask[418:444,268:495]=255
    mask[:70,400:]=0
    for k,pos in poses.items():
        x,y=pos-origin
        f=read(FRAMES/(k+'.png'))
        pts,d=refs[k]
        xy.append(pts+pos.astype('f'))
        desc.append(d)
        m=mask.copy()
        if loc[k][1]:
            u,v=loc[k][1]
            cv.rectangle(m,(u-41,v-95),(u+42,v+38),0,-1)
        val=cv.distanceTransform(np.pad(m,1),cv.DIST_L2,3)[1:-1,1:-1].astype('uint8')
        roi=scores[y:y+480,x:x+640]
        use=val>roi
        roi[use]=val[use]
        canvas[y:y+480,x:x+640][use]=f[use]
    cv.imencode('.jpg',canvas)[1].tofile(str(dest/'map.jpg'))
    np.savez_compressed(dest/'features.npz',xy=np.vstack(xy),desc=np.vstack(desc),origin=origin)
    (dest/'layout.json').write_text(json.dumps({k:v.tolist() for k,v in poses.items()}))
    print(scene,len(poses),(w,h),flush=True)

def main():
    loc=json.loads((NEW/'locations.json').read_text())
    groups=defaultdict(list)
    previous=None
    for scene,k in json.loads((NEW/'frames.json').read_text()):
        # 跳过切图后首个采样，地图名可能先于背景更新。
        changed=previous is not None and previous!=scene
        previous=scene
        if not changed and not holdout(k):groups[scene].append(k)
    for scene in sorted(groups,key=lambda s:(s!='diyu',len(groups[s]))):
        build(scene,groups[scene],loc)

if __name__=='__main__':main()
