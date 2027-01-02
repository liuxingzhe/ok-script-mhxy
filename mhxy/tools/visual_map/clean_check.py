"""遮挡少录像回放。同帧比较，旧库命中只提供局部位置。"""
import csv
from collections import defaultdict
from extend import NEW,FRAMES,cv,np,json,read,extract,shift,holdout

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

def overview():
    board=np.zeros((4*200,4*280,3),np.uint8)
    marks={'diyu':('lunhuisi_entrance','2_1_004620',263,139),
           'lunhuisi':('bai_wuchang','2_1_004644',163,95)}
    for i,path in enumerate(sorted(NEW.glob('*/map.jpg'))):
        scene=path.parent.name
        img=read(path)
        if scene in marks:
            name,key,x,y=marks[scene]
            layout=json.loads(path.with_name('layout.json').read_text())
            if key in layout:
                with np.load(path.with_name('features.npz')) as data:
                    p=np.array(layout[key])+[x,y]-data['origin']
                cv.circle(img,tuple(p),36,(0,255,255),4)
                cv.putText(img,name,tuple(p+[40,0]),0,.8,(0,255,255),2)
                cv.imencode('.jpg',img)[1].tofile(str(path.with_name('marked.jpg')))
        y,x=i//4*200,i%4*280
        r=min(276/img.shape[1],170/img.shape[0])
        thumb=cv.resize(img,None,fx=r,fy=r,interpolation=cv.INTER_AREA)
        board[y:y+len(thumb),x:x+thumb.shape[1]]=thumb
        cv.putText(board,scene,(x+5,y+190),0,.55,(255,255,255),1)
    cv.imencode('.jpg',board)[1].tofile(str(NEW/'overview.jpg'))

def check():
    overview()
    loc=json.loads((NEW/'locations.json').read_text())
    old={r[1]:int(r[5]>0) for r in json.loads((NEW/'baseline.json').read_text())}
    counts=defaultdict(lambda:np.zeros(6,int))
    errors=[]
    last=None
    video=cv.VideoWriter(str(NEW/'replay.mp4'),cv.VideoWriter_fourcc(*'mp4v'),3,(640,480))
    if not video.isOpened():raise IOError('mp4v')
    with (NEW/'check.csv').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow('scene frame old matches x y hud_x hud_y error'.split())
        for scene,k in json.loads((NEW/'frames.json').read_text()):
            if not holdout(k):continue
            if scene!=last:
                gps=CoordinateGPS(scene)
                last=scene
            f=read(FRAMES/(k+'.png'))
            h=gps.locate(f)
            hud,foot=loc[k]
            xy=['','']
            err=''
            if h and foot:
                xy=np.round((h[0]+foot)/[20,-20],2).tolist()
                cv.circle(f,tuple(map(int,foot)),7,(0,255,255),2)
                if hud:
                    err=round(float(np.linalg.norm(np.subtract(xy,hud))),2)
                    errors.append(err)
            ok=int(bool(h))
            b=old.get(k,0)
            counts[scene]+=[1,ok,int(k in old),b,max(ok,b),int(err!='')]
            w.writerow([scene,k,old.get(k,''),h[1] if h else 0,*xy,*(hud or ['','']),err])
            label=str(xy) if h and foot else ('view only' if h else 'old fragment' if b else 'unknown')
            cv.rectangle(f,(0,447),(639,479),0,-1)
            cv.putText(f,f'{scene} GPS {label} HUD {hud}',(5,470),0,.55,(255,255,255),1,cv.LINE_AA)
            video.write(f)
    video.release()
    with (NEW/'summary.csv').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow('scene frames new_hits baseline_frames old_hits union_hits compared'.split())
        for s,v in counts.items():w.writerow([s,*v])
    print(sum(counts.values()),np.percentile(errors,[50,95]),sum(e<=2 for e in errors))

if __name__=='__main__':check()
