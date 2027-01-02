"""只读预览用双库定位。保留不可靠图块的本地坐标。"""
import csv
from collections import defaultdict
if __package__:
    from .gps import GPS,Player,BASE,cv,np,json,CoordinateGPS,NEW,FRAMES
else:
    from gps import GPS,Player,BASE,cv,np,json,CoordinateGPS,NEW,FRAMES

def calibrate():
    offsets=defaultdict(list)
    counts=defaultdict(lambda:np.zeros(4,int))
    with (NEW/'cross.csv').open() as file:
        for r in csv.DictReader(file):
            scene=r['scene']
            old,new=bool(r['part']),bool(r['gx'])
            counts[scene]+=[1,old,new,old or new]
            if old and new and int(r['inliers'])>=20:
                offsets[scene,r['part']].append([float(r['gx'])-int(r['x']),float(r['gy'])-int(r['y'])])
    links=defaultdict(dict)
    for (scene,part),values in offsets.items():
        center=np.median(values,axis=0)
        if len(values)>=3 and np.mean(np.linalg.norm(values-center,axis=1)<12)>=.9:
            links[scene][part]=np.rint(center).astype(int).tolist()
    (NEW/'links.json').write_text(json.dumps(links,indent=2))
    with (NEW/'cross_summary.csv').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow('scene frames old new either'.split())
        for s,c in counts.items():w.writerow([s,*c])
    print(sum(counts.values()),sum(map(len,links.values())))

class DualGPS(GPS):
    def __init__(self):
        super().__init__()
        self.links=json.loads((NEW/'links.json').read_text())
        catalog = NEW/'landmarks.json'
        self.landmarks = json.loads(catalog.read_text('utf8')) if catalog.exists() else {}
        template=FRAMES/'2_1_004320.png'
        if template.exists():
            self.player=BothPlayers(self.player,Player(template,(288,246,65,17),14))

    def load(self,scene):
        if self.scene==scene:return
        self.local=(BASE/scene/'features.npz').exists()
        self.world=CoordinateGPS(scene) if (NEW/scene/'features.npz').exists() else None
        if self.local:
            super().load(scene)
        else:
            self.scene,self.points,self.last=scene,{},None
            self.trail.clear()
        for pid,parts in self.landmarks.items():
            if pid.startswith(scene+'.'):
                self.points.setdefault(pid,{}).update(parts)
        self.offset=self.links.get(scene,{})
        for points in self.points.values():
            estimates=[np.add(points[k],v) for k,v in self.offset.items() if k in points]
            if '-1' not in points and estimates and np.max(np.ptp(estimates,axis=0))<30:
                points['-1']=np.rint(np.median(estimates,axis=0)).astype(int).tolist()
        # 录像中人工核对的参考点，只供显示。
        for name,key,point in [('diyu.lunhuisi_entrance','2_1_004620',(263,139)),
                               ('lunhuisi.bai_wuchang','2_1_004644',(163,95))]:
            if self.world and name.startswith(scene+'.'):
                layout=json.loads((NEW/scene/'layout.json').read_text())
                if key in layout:self.points[name]={'-1':np.add(layout[key],point).tolist()}

    def draw(self,f,scene,target=None):
        self.load(scene)
        self.prefer_local=target in self.points and '-1' not in self.points[target]
        return super().draw(f,scene,target)

    def locate(self,f):
        if self.local and getattr(self,'prefer_local',False):
            old=super().locate(f)
            if old:return old
        hit=self.world.locate(f) if self.world else None
        if hit:return -1,np.rint(hit[0]).astype(int),hit[1]
        old=super().locate(f) if self.local and not getattr(self,'prefer_local',False) else None
        if old and str(old[0]) in self.offset:
            return -1,old[1]+self.offset[str(old[0])],old[2]
        return old

class BothPlayers:
    def __init__(self,*players):
        self.players=players

    def at(self,f):
        found=[p for player in self.players if (p:=player.at(f)) is not None]
        return found[0] if len(found)==1 else None

if __name__=='__main__':calibrate()
