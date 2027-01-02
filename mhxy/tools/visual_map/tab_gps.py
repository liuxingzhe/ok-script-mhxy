"""只读地府录像。先运行 build.py，再运行本文件。"""
import csv

from locate import cv, np, VIDEO, OUT, frames, Locator
from mhxy.core.navigation.tab_map import PANELS, TAB_TITLES, TabMap
from mhxy.core.navigation.hover import read_hover
from mhxy.core.vision.window import window_hits

BATCH = VIDEO/"长安-奥莱，地府-北俱"
CLIPS = [(VIDEO/"1.mp4",275,300),(VIDEO/"2.mp4",0,42),(BATCH/"4.mp4",23,77)]
TITLE = "地府"

def panel(f,hits):
    # 压缩录像边缘亮度不稳定，用图标定位，标题与路径双重确认
    w,h,offset,scale = PANELS[TITLE]
    gray = cv.cvtColor(f,cv.COLOR_BGR2GRAY)
    for hit in hits:
        if hit["name"]!="地图窗口":
            continue
        x,y = hit["xyxy"][:2]
        l,t = x-1,y+18
        if l<0 or t<0 or l+w>=640 or t+h>=480:
            continue
        u,v = l+(w+1)//2-14,t+3
        if all(((gray[b:b+14,a:a+28]>135)^TAB_TITLES[TITLE]).mean()<.10
               for a,b in [(u,v),(u-offset,v+29)]):
            return TabMap(TITLE,(l+10,t+h-11),(l+10,t+59,l+w-84,t+h-9),scale)

def redness(f):
    b,g,r = cv.split(f)
    return cv.subtract(r,cv.max(b,g))

def marker(f,p,patch):
    l,t,r,b = p.bounds
    body = f[t:b,l:r]
    score = cv.matchTemplate(redness(body),redness(patch),cv.TM_CCOEFF_NORMED)
    score[cv.blur(redness(body),(7,7))[6:-6,6:-6]<54] = -1
    _,best,_,(x,y) = cv.minMaxLoc(score)
    score[max(0,y-10):y+11,max(0,x-10):x+11] = -1
    if best<.83 or best-score.max()<.06:
        return None
    u,v = l+x+6,t+y+6
    ox,oy = p.origin
    sx,sy = p.scale
    return (u,v),np.array([(u-ox)/sx,(oy-v)/sy]),best

def main():
    OUT.mkdir(exist_ok=True)
    # 建图批次第一段 276 秒，在地图内容内截取人物红点
    _,ref,_ = next(frames(CLIPS[0][0],276,277))
    p = panel(ref,window_hits(ref))
    l,t,_,_ = p.bounds
    patch = ref[t+248:t+261,l+304:l+317].copy()
    rows,following = [],{}
    for path,start,end in CLIPS:
        prev = None
        for sec,f,blocked in frames(path,start,end,step=3):
            if not blocked:
                if rows and rows[-1][0]==path.stem:
                    following.setdefault(rows[-1][:2],(sec,f))
                prev = (sec,f)
                continue
            p = panel(f,window_hits(f))
            if not p:
                continue
            m = marker(f,p,patch)
            rows.append((path.stem,sec,f,p,m,prev))

    report(rows,following)

def hover(f,p):
    white = (cv.cvtColor(f,cv.COLOR_BGR2GRAY)>160).astype(np.uint8)
    bars = cv.morphologyEx(white[:-25]&white[25:],cv.MORPH_OPEN,np.ones((1,36),np.uint8))
    for x,y,w,h,_ in cv.connectedComponentsWithStats(bars)[2][1:]:
        tip = (int(x+w//2),int(y+34))
        xy = read_hover(f,tip)
        if xy and p.bounds[0]<=tip[0]<p.bounds[2] and p.bounds[1]<=tip[1]<p.bounds[3]:
            return xy

def report(rows,following):
    groups = []
    for row in rows:
        if not groups or row[0]!=groups[-1][-1][0] or row[1]-groups[-1][-1][1]>.3:
            groups.append([])
        groups[-1].append(row)
    loc = Locator("SIFT")
    views,samples,links = [],[],[]
    for group in groups:
        valid = []
        for k,s,f,p,m,prev in group:
            xy = hover(f,p)
            samples.append([k,s,*p.bounds[:2],*(m[0] if m else ('','')),
                            *(m[1].round(2) if m else ('','')),round(m[2],3) if m else '',
                            *(xy or ('',''))])
            if m:
                valid.append((k,s,f,p,m,prev,xy))
        if not valid:
            continue
        k,s,f,p,m,prev,xy = valid[0]
        end = valid[-1][4][1]
        # 只允许紧邻、连续且稳定的读数作为候选；交易窗后的关联只作诊断。
        stable = (len(valid)>=3 and valid[2][1]-s<=.26 and
                  all(np.linalg.norm(v[4][1]-m[1])<1 for v in valid[:3]))
        hit = loc.locate(prev[1]) if prev else None
        lag = round(s-prev[0],3) if prev else None
        mode = "candidate" if hit and lag<=.25 and stable else "review"
        after = following.get(group[-1][:2])
        post = loc.locate(after[1]) if after else None
        gap = round(after[0]-valid[-1][1],3) if after else None
        if (post and gap<=.25 and len(valid)>=3 and valid[-1][1]-valid[-3][1]<=.26
                and all(np.linalg.norm(v[4][1]-end)<1 for v in valid[-3:])):
            mode = "after_candidate"
        links.append([k,s,*m[1].round(1),*end.round(1),prev[0] if prev else '',lag,
                      *(hit[0].round(1) if hit else ('','')),gap,*(post[0].round(1) if post else ('','')),mode])
        # 预览选有悬浮提示的帧，红点是人物，黄色提示只代表光标。
        k,s,f,p,m,prev,xy = next((v for v in valid if v[-1]),valid[0])
        view = f.copy()
        cv.circle(view,m[0],11,(0,255,0),2)
        cv.rectangle(view,(0,416),(639,479),(21,23,30),-1)
        a,b = np.rint(m[1]).astype(int)
        cv.putText(view,f"{k}.mp4   {s:.3f}s     player ~({a},{b})",(10,441),0,.68,(80,255,80),2)
        cv.putText(view,f"hover {xy or '-'}     {mode}",(10,468),0,.66,(0,220,255),1,cv.LINE_AA)
        views.append(cv.resize(view,(400,300),interpolation=cv.INTER_AREA))
    for name,fields,data in [
        ("tab_frames","video sec left top dot_u dot_v player_x_est player_y_est score hover_x hover_y",samples),
        ("tab_links","video sec start_x start_y end_x end_y prev_sec gap viewport_x viewport_y post_gap post_x post_y status",links)]:
        with (OUT/(name+".csv")).open("w",newline="") as fp:
            w = csv.writer(fp)
            w.writerow(fields.split())
            w.writerows(data)
    if views:
        if len(views)%2:
            views.append(np.zeros_like(views[0]))
        grid = np.vstack([np.hstack(views[i:i+2]) for i in range(0,len(views),2)])
        cv.imencode(".jpg",grid)[1].tofile(str(OUT/"tab_preview.jpg"))
    print(len(groups),len(samples),sum(r[4]!='' for r in samples),sum(r[-1]!='' for r in samples))
    for row in links: print(*row)

if __name__=="__main__":
    main()
