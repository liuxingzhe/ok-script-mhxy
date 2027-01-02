"""独立视觉定位。坐标仅在同一场景、同一图块内可比较。"""
if __package__:
    from .atlas import BASE,CACHE,ROOT,MAPS,cv,np,json,read,extract
    from .locate import shift,OUT
else:
    from atlas import BASE,CACHE,ROOT,MAPS,cv,np,json,read,extract
    from locate import shift,OUT
from collections import deque

NEW=BASE/'clean'
FRAMES=NEW/'frames'

class CoordinateGPS:
    def __init__(self,scene):
        with np.load(NEW/scene/'features.npz') as z:
            self.ref=z['xy'],z['desc']
        self.index=cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48))
        self.index.add([self.ref[1]])
        self.index.train()

    def locate(self,frame):
        hit=shift(extract(frame),self.ref,'SIFT',self.index)
        if hit and len(hit[1])>=12 and np.prod(np.ptp(hit[1],axis=0))>13000:
            return hit[0],len(hit[1])

def name_image(f):
    b,g,r=cv.split(f)
    return cv.addWeighted(g,1,cv.GaussianBlur(g,(7,7),1.6),-1,128)
class Player:
    """仅适用于本录像的角色名和字号。返回角色脚点估计，遮挡或有多个强响应时放弃。"""
    def __init__(self, source=CACHE/'0_1_004800.png', box=(291,335,59,15), rise=38):
        x,y,w,h=box
        self.patch=name_image(read(source))[y:y+h,x:x+w]
        self.offset=np.array([w//2,-rise])
    def at(self,f):
        heat=cv.matchTemplate(name_image(f),self.patch,cv.TM_CCOEFF_NORMED)
        _,score,_,(x,y)=cv.minMaxLoc(heat)
        if score<.55 or y < -self.offset[1]:return None
        heat[max(0,y-9):y+10,max(0,x-28):x+29]=0
        if heat.max()>score-.08:return None
        return np.array([x,y])+self.offset

class GPS:
    def __init__(self):
        self.player=Player()
        self.scene=None
        self.trail=deque(maxlen=80)
        self.last=None

    def load(self,scene):
        if self.scene==scene:return
        self.scene=None
        self.trail.clear()
        self.last=None
        folder=BASE/scene
        with np.load(folder/'features.npz') as z:
            # 用相距足够远的虚拟横坐标区分碎片，避免不同图块的位移票数相加。
            xy,d=z['xy'],z['desc']
            xy[:,0]+=z['part']*32768
        self.ref=(xy,d)
        self.idx=cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48))
        self.idx.add([d])
        self.idx.train()
        self.scene=scene
        path=folder/'points.json'
        self.points=json.loads(path.read_text()) if path.exists() else {}

    def locate(self,f):
        hit=shift(extract(f),self.ref,'SIFT',self.idx)
        if not hit:return None
        delta,good=hit
        if len(good)<12 or np.prod(np.ptp(good,axis=0))<13000:return None
        part=int(np.floor((delta[0]+640)/32768))
        return part,np.rint(delta).astype(int)-[part*32768,0],len(good)

    def draw(self,f,scene,target=None):
        out=f.copy()
        self.load(scene)
        foot=self.player.at(f)
        hit=self.locate(f)
        info=f'{scene}  unknown'
        d=None
        if foot is not None:cv.circle(out,tuple(foot),7,(255,150,0),2)
        if hit is not None:
            part,origin,n=hit
            if self.last!=part:self.trail.clear()
            self.last=part
            info=f'{scene} world   matches {n}' if part==-1 else f'{scene} #{part}   matches {n}'
            if foot is not None:
                p=origin+foot
                self.trail.append(p)
                info+=f'   game {p[0]/20:.1f},{-p[1]/20:.1f}' if part==-1 else f'   player {p[0]},{p[1]}'
                if len(self.trail)>1:
                    cv.polylines(out,[np.int32(self.trail)-np.int32(origin)],False,(215,60,220),2)
            else:
                self.trail.clear()
                info+='   player ?'
            if target in self.points and str(part) in self.points[target]:
                xy=np.array(self.points[target][str(part)])-origin
                if foot is not None:
                    d=round(float(np.linalg.norm(xy-foot)))
                    cv.arrowedLine(out,tuple(foot),tuple(xy),(0,230,255),2)
                cv.circle(out,tuple(xy),16,(0,40,255),2)
        else:
            self.trail.clear()
        cv.rectangle(out,(0,434),(639,479),(20,22,24),-1)
        for j,s in enumerate([info,f'{target or "no target"}    distance {d if d is not None else "?"} px']):
            cv.putText(out,s,(8,452+j*20),0,.51,(240,240,240),1,cv.LINE_AA)
        return out,hit,foot,d

def anchors():
    # 仅关联同一原图上复核过的 NPC 与地形标注。用人物框中心作为目标参考点。
    labels=ROOT/'train/annotation'
    targets={p['id']:m['id'] for m in MAPS for p in m['points']}
    groups={}
    for path in sorted((labels/'npc/reviewed').glob('video_*.json')):
        terrain=labels/'terrain'/path.name
        if not terrain.exists():continue
        boxes,areas=[json.loads(p.read_text('utf-8-sig'))['shapes'] for p in [path,terrain]]
        if len(boxes)!=1 or len(areas)!=1:continue
        area=areas[0]['label']
        if area not in targets:continue
        groups.setdefault(targets[area],[]).append((path,area,np.mean(boxes[0]['points'],axis=0)))
    gps=GPS()
    for scene,items in groups.items():
        folder=BASE/scene
        if not (folder/'features.npz').exists():continue
        gps.load(scene)
        points={}
        for path,label,center in items:
            hit=gps.locate(read(path.with_suffix('.png')))
            if hit:
                part,origin,_=hit
                points.setdefault(label,{})[str(part)]=np.rint(origin+center).astype(int).tolist()
        (folder/'points.json').write_text(json.dumps(points,indent=2))
        print(scene,list(points),flush=True)

if __name__=='__main__':anchors()
