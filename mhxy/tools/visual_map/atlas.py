"""直接运行，建立只读录像定位库。每个分片有独立坐标系。"""
import csv
import json
from collections import defaultdict
if __package__:
    from .locate import ROOT, VIDEO, OUT, cv, np, features, shift, window_hits
else:
    from locate import ROOT, VIDEO, OUT, cv, np, features, shift, window_hits
from mhxy.core.vision.detector import Vision

BASE=OUT/'atlas'
MAPS=json.loads((ROOT/'assets/world_map.json').read_text('utf8'))['maps']
IDS={n:m['id'] for m in MAPS for n in [m['name'],*m.get('aliases',[])]}
CLIPS=[(VIDEO,135),(VIDEO/'长安-奥莱，地府-北俱',12)]
CACHE=BASE/'frames'

def read(path):
    return cv.imdecode(np.frombuffer(path.read_bytes(),np.uint8),1)

def collect():
    vision=Vision()
    CACHE.mkdir(exist_ok=True,parents=True)
    rows=[]
    for batch,(folder,skip) in enumerate(CLIPS):
        for path in sorted(folder.glob('*.mp4')):
            cap=cv.VideoCapture(str(path))
            fps=cap.get(5)
            if fps<=0 or (cap.get(3),cap.get(4))!=(640,480):raise ValueError(path)
            first=round(skip*fps) if path.stem=='1' else 0
            if first and not cap.set(1,first):raise ValueError(path)
            # 录像每秒两帧，第二批每隔一秒留出一次回放样本
            i=first
            last=None
            while cap.grab():
                n=i
                i+=1
                if n%round(fps/2):continue
                ok,f=cap.retrieve()
                if not ok:raise EOFError(path)
                scene=IDS.get(vision.read_scene(f))
                if not scene or window_hits(f):continue
                token=f'{batch}_{path.stem}_{n:06d}'
                test=batch==1 and n%round(fps)==0
                if not test:
                    small=cv.resize(f,(48,36),interpolation=cv.INTER_AREA)
                    if last is not None and cv.norm(last,small,cv.NORM_L1)/small.size<5:continue
                    last=small
                cv.imencode('.png',f)[1].tofile(str(CACHE/(token+'.png')))
                rows.append([scene,token,n/fps,int(test)])
            cap.release()
            print(path.name,len(rows),flush=True)
    (BASE/'frames.json').write_text(json.dumps(rows),'utf8')


def grouped():
    groups=defaultdict(list)
    for scene,key,sec,test in json.loads((BASE/'frames.json').read_text()):
        groups[scene].append((key,sec,test))
    return groups

def extract(f):
    xy,d=features(f,'SIFT')
    return (xy[:420],d[:420]) if d is not None else (xy,d)

def register(keys):
    # 在近邻及外观相似帧之间建立平移边，限制匹配集中在单个玩家身上。
    data=[]
    edges=[]
    thumbs=[]
    for i,k in enumerate(keys):
        f=read(CACHE/(k+'.png'))
        xy,d=extract(f)
        thumb=cv.resize(f[90:418,40:475],(12,9),interpolation=cv.INTER_AREA).astype('f')
        if i:
            distances=np.mean(np.abs(np.stack(thumbs)-thumb),axis=(1,2,3))
            for j in sorted(set(range(max(0,i-2),i))|set(np.argsort(distances)[:3])):
                h=shift((xy,d),data[j],'SIFT')
                if h and len(h[1])>=12 and np.prod(np.ptp(h[1],axis=0))>13000:
                    edges.append((len(h[1]),i,int(j),np.rint(h[0]).astype(int)))
        thumbs.append(thumb)
        data.append((xy,d))
    # 按支持度合并；分片原点仅在片内有意义。
    parts={i:{i:np.zeros(2,int)} for i in range(len(keys))}
    owner=list(range(len(keys)))
    for _,i,j,v in sorted(edges,key=lambda e:-e[0]):
        a,b=owner[i],owner[j]
        if a==b:continue
        offset=parts[b][j]+v-parts[a][i]
        for n,p in parts.pop(a).items():
            parts[b][n]=p+offset
            owner[n]=b
    return sorted(parts.values(),key=len,reverse=True),data

def build(scene,keys):
    from locate import MASK
    folder=BASE/scene
    folder.mkdir(exist_ok=True)
    parts,data=register(keys)
    coords,desc,ids=[],[],[]
    layout={}
    mask=MASK.copy()
    mask[151:304,265:382]=255
    weight=cv.distanceTransform(np.pad(mask,1),cv.DIST_L2,3)[1:-1,1:-1]
    for part,nodes in enumerate(parts):
        origin=np.min(list(nodes.values()),axis=0)
        w,h=np.max(list(nodes.values()),axis=0)-origin+[640,480]
        if w*h>40000000:raise ValueError((scene,w,h))
        canvas=np.zeros((h,w,3),np.uint8)
        quality=np.zeros((h,w),np.float32)
        refs=[]
        for i,p in nodes.items():
            x,y=delta=p-origin
            layout[keys[i]]=[part,int(x),int(y)]
            if any(np.linalg.norm(r-delta)<75 for r in refs):continue
            xy,d=data[i]
            if d is None:continue
            refs.append(delta)
            coords.append(xy+delta.astype('f'))
            desc.append(d)
            ids.extend([part]*len(xy))
            f=read(CACHE/(keys[i]+'.png'))
            region=quality[y:y+480,x:x+640]
            use=weight>region
            region[use]=weight[use]
            canvas[y:y+480,x:x+640][use]=f[use]
        cv.imencode('.jpg',canvas)[1].tofile(str(folder/f'part_{part}.jpg'))
    if not desc:raise ValueError(scene)
    np.savez_compressed(folder/'features.npz',xy=np.vstack(coords),desc=np.vstack(desc),part=np.array(ids))
    (folder/'layout.json').write_text(json.dumps(layout),'utf8')
    print(scene,len(keys),len(parts),len(parts[0]),flush=True)

def main():
    manifest=BASE/'sources.json'
    sources=[[str(p),skip,p.stat().st_size,p.stat().st_mtime_ns]
             for folder,skip in CLIPS for p in sorted(folder.glob('*.mp4'))]
    if not sources:raise FileNotFoundError(VIDEO)
    if not (BASE/'frames.json').exists() or not manifest.exists() or json.loads(manifest.read_text())!=sources:
        collect()
        manifest.write_text(json.dumps(sources))
    for scene,items in grouped().items():
        keys=[k for k,s,test in items if not test]
        if keys:build(scene,keys)

if __name__=='__main__':main()

