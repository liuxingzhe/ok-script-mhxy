"""先用旧库测新票，再用低遮挡帧对齐、填补旧图块。"""
from atlas import BASE,VIDEO,Vision,IDS,cv,np,json,csv,window_hits,read,extract,CACHE
from gps import GPS
from locate import shift,MASK

FOLDER=VIDEO/'遮挡少'
NEW=BASE/'clean'
FRAMES=NEW/'frames'

def scan():
    FRAMES.mkdir(parents=True,exist_ok=True)
    vision=Vision()
    rows=[]
    for path in sorted(FOLDER.glob('*.mp4')):
        cap=cv.VideoCapture(str(path))
        if cap.get(5)!=24 or cap.get(3)!=640 or cap.get(4)!=480:raise ValueError(path)
        n=0
        while cap.grab():
            i=n
            n+=1
            if i%12: continue
            ok,f=cap.retrieve()
            if not ok:raise EOFError(path)
            scene=IDS.get(vision.read_scene(f))
            if scene and not window_hits(f):
                k=f'2_{path.stem}_{i:06d}'
                cv.imencode('.png',f)[1].tofile(str(FRAMES/(k+'.png')))
                rows.append([scene,k])
        cap.release()
        print(path.name,len(rows),flush=True)
    (NEW/'frames.json').write_text(json.dumps(rows))

def baseline():
    gps=GPS()
    rows=[]
    for scene,k in sorted(json.loads((NEW/'frames.json').read_text())):
        if int(k.split('_')[-1])%24:continue
        f=read(FRAMES/(k+'.png'))
        if not (BASE/scene/'features.npz').exists():continue
        gps.load(scene)
        hit=gps.locate(f)
        foot=gps.player.at(f)
        part,v,n=hit or (None,[None,None],0)
        rows.append([scene,k,part,*map(lambda x:int(x) if x is not None else None,v),n,foot is not None])
    (NEW/'baseline.json').write_text(json.dumps(rows))
    print('baseline',len(rows),sum(bool(r[5]) for r in rows),sum(r[-1] for r in rows),flush=True)

def positions():
    from gps import Player
    player=Player(FRAMES/'2_1_004320.png',(288,246,65,17),14)
    v=Vision()
    data={}
    for scene,k in json.loads((NEW/'frames.json').read_text()):
        f=read(FRAMES/(k+'.png'))
        result=v.read_position(f)
        foot=player.at(f)
        xy=list(map(int,result[1:])) if result and IDS.get(result[0])==scene else None
        data[k]=[xy,foot.tolist() if foot is not None else None]
    (NEW/'locations.json').write_text(json.dumps(data))
    print(len(data),sum(bool(x) for x,y in data.values()),sum(bool(y) for x,y in data.values()))

if __name__=='__main__':
    scan()
    baseline()
    positions()
