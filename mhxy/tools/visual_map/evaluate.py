"""独立录像回放，灰色为窗口过滤，红圈为预测，蓝圈为人工参考。"""
import csv
import json
from time import perf_counter
from locate import VIDEO,OUT,Locator,frames,cv,np

CHECK = {32:("merchant",308,247),45:("goods",310,108),60:("merchant",320,232),
         74:("portal",481,424),75:("portal",407,424)}

def main():
    pts = json.loads((OUT/'points.json').read_text())
    models = {k:Locator(k) for k in ("ORB","SIFT")}
    stream = VIDEO/"长安-奥莱，地府-北俱"/"4.mp4"
    writer = cv.VideoWriter(str(OUT/"replay.mp4"),cv.VideoWriter_fourcc(*"mp4v"),4,(1280,480))
    if not writer.isOpened():
        raise OSError("无法写入回放")
    atlas = cv.imdecode(np.fromfile(str(OUT/'map.png'),np.uint8),1)
    trails = {k:cv.resize(atlas,None,fx=.38,fy=.38) for k in models}
    rows = []
    for t,f,blocked in frames(stream,23,76):
        views = []
        for kind,model in models.items():
            view = f.copy()
            start = perf_counter()
            hit = None if blocked else model.locate(f)
            ms = (perf_counter()-start)*1000
            status = "filtered" if blocked else "unknown"
            x=y=err=""
            count = 0
            if hit is not None:
                v,good = hit
                x,y = np.rint(v).astype(int)
                status = "templates" if len(good)==2 else "matched"
                center = tuple(np.rint((v+[320,240])*.38).astype(int))
                cv.circle(trails[kind],center,2,(230,50,220),-1)
                mini = trails[kind].copy()
                cv.rectangle(mini,tuple(np.rint(v*.38).astype(int)),tuple(np.rint((v+[640,480])*.38).astype(int)),(0,230,255),2)
                cv.imencode(".jpg",mini)[1].tofile(str(OUT/(kind+"_track.jpg")))
                count = len(good)
                for p in good:
                    cv.circle(view,tuple(p.astype(int)),2,(0,255,0),-1)
                for label in ("merchant","goods","portal"):
                    a,b = np.rint(pts[label]-v).astype(int)
                    if 0<=a<640 and 0<=b<480:
                        cv.circle(view,(a,b),17,(0,0,255),2)
                        cv.putText(view,label,(a-30,b-22),0,.6,(0,0,255),2)
            if t in CHECK:
                label,u,w = CHECK[t]
                cv.circle(view,(u,w),12,(255,150,0),2)
                if hit is not None:
                    err = round(float(np.linalg.norm(pts[label]-v-[u,w])),1)
            rows.append([t,kind,status,x,y,count,round(ms,2),err])
            cv.rectangle(view,(0,450),(640,480),(15,15,15),-1)
            cv.putText(view,f"{kind} {t:.2f}s {status}  xy {x},{y}  n={count}  {ms:.0f}ms",(5,472),0,.55,(255,255,255),1,cv.LINE_AA)
            views.append(view)
        pair = np.hstack(views)
        writer.write(pair)
        if t in CHECK:
            cv.imencode('.jpg',pair)[1].tofile(str(OUT/f"check_{int(t)}.jpg"))
    writer.release()
    with (OUT/"metrics.csv").open("w",newline="") as fp:
        w = csv.writer(fp)
        w.writerow("seconds method status viewport_x viewport_y inliers ms anchor_error_px".split())
        w.writerows(rows)
    for k in models:
        data = [r for r in rows if r[1]==k and r[2]!="filtered"]
        print(k,len(data),sum(r[2]!="unknown" for r in data),np.percentile([r[6] for r in data],[50,95]))
        print([(r[0],r[-1]) for r in data if r[0] in CHECK])

if __name__=="__main__":
    main()
