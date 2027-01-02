"""直接运行默认离线回放。LIVE=True 时只读 HDMI，不发送任何输入。"""
from time import perf_counter
import csv
from atlas import BASE,CACHE,IDS,Vision,cv,np,grouped,read,window_hits
from gps import GPS,anchors

LIVE=False
# 关闭后运行原始整库回测。
DASHBOARD=True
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
    from monitor import Monitor,NEW
    from arena import Arena
    arena=Arena()
    monitor=Monitor()
    crop,vision=RecordingWindow(),Vision()
    previous=None
    camera=Camera()
    seq=None
    try:
        while True:
            sample=camera.wait_frame(after=seq,timeout=3 if seq else 10)
            if sample is None:break
            full,seq,_=sample
            f,_=crop.find(full)
            scene=IDS.get(vision.read_scene(f)) if f is not None else None
            reason=''
            if f is None:
                f=np.zeros((480,640,3),np.uint8)
                reason='等待游戏窗口'
            elif not scene or scene!=previous:
                reason='等待地图稳定'
            elif arena.matches(f):
                reason='战斗暂停'
            elif window_hits(f):
                reason='窗口遮挡'
            elif not ((BASE/scene/'features.npz').exists() or
                      hasattr(monitor.gps,'links') and (NEW/scene/'features.npz').exists()):
                reason='缺少地图库'
            previous=scene
            view=monitor.render(f,scene,TARGET,reason)
            cv.imshow('Visual GPS',view)
            if cv.waitKey(1)==27 or cv.getWindowProperty('Visual GPS',cv.WND_PROP_VISIBLE)<1:break
    finally:
        camera.close()
        cv.destroyAllWindows()

if __name__=='__main__':
    if LIVE:
        live()
    elif DASHBOARD and (BASE/'clean'/'links.json').exists():
        from monitor import demo
        demo(TARGET)
    else:
        replay()
