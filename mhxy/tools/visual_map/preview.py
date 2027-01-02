"""直接运行默认离线回放。LIVE=True 时只读 HDMI，不发送任何输入。"""
from time import perf_counter
import csv
from atlas import BASE,CACHE,IDS,Vision,cv,np,grouped,read,window_hits
from gps import GPS,anchors

LIVE=False
# 仅用于显示方向和像素距离，不会驱动游戏。替换成 world_map.json 中的地点 ID。
TARGET='diyu.merchant'

def replay():
    anchors()
    gps=GPS()
    writer=cv.VideoWriter(str(BASE/'preview.mp4'),cv.VideoWriter_fourcc(*'mp4v'),4,(640,480))
    if not writer.isOpened():raise OSError('无法打开回放输出')
    try:
        with (BASE/'results.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow('scene frame part x y matches foot_x foot_y target distance ms'.split())
            for scene,items in grouped().items():
                if not (BASE/scene/'features.npz').exists():continue
                gps.load(scene)
                previous=None
                for key,sec,test in items:
                    if not test:continue
                    if previous is None or sec-previous!=1:gps.trail.clear()
                    previous=sec
                    frame=read(CACHE/(key+'.png'))
                    target=TARGET if TARGET.startswith(scene+'.') else next(iter(gps.points),None)
                    start=perf_counter()
                    out,hit,foot,d=gps.draw(frame,scene,target)
                    elapsed=round(1000*(perf_counter()-start),2)
                    writer.write(out)
                    part,xy,n=hit or ('',('',''),0)
                    w.writerow([scene,key,part,*xy,n,*(foot if foot is not None else ('','')),target,d,elapsed])
                print(scene,flush=True)
    finally:
        writer.release()

    from report import report
    report()

def live():
    from mhxy.tools.record_hdmi import RecordingWindow
    from mhxy.core.device.camera import Camera
    crop,vision,gps=RecordingWindow(),Vision(),GPS()
    camera=Camera()
    seq=None
    try:
        while True:
            sample=camera.wait_frame(after=seq,timeout=3 if seq else 10)
            if sample is None:break
            full,seq,_=sample
            f,_=crop.find(full)
            if f is not None:
                scene=IDS.get(vision.read_scene(f))
                if scene and (BASE/scene/'features.npz').exists() and not window_hits(f):
                    view=gps.draw(f,scene,TARGET)[0]
                else:
                    gps.trail.clear()
                    view=f.copy()
                    cv.putText(view,'GPS paused',(20,410),0,.7,(0,210,255),2)
            else:
                gps.trail.clear()
                view=np.zeros((480,640,3),np.uint8)
                cv.putText(view,'Waiting for game window',(80,240),0,.8,(255,255,255),2)
            cv.imshow('Visual GPS',view)
            if cv.waitKey(1)==27 or cv.getWindowProperty('Visual GPS',cv.WND_PROP_VISIBLE)<1:break
    finally:
        camera.close()
        cv.destroyAllWindows()

if __name__=='__main__':
    live() if LIVE else replay()
