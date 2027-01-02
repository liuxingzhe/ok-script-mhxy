"""用第一批地府片段建图，独立运行本文件。"""
import json
from locate import OUT, VIDEO, MASK, frames, features, shift, cv, np

def build():
    OUT.mkdir(exist_ok=True)
    images = {(p,t):f for p,start,end in [(1,275,287),(2,5,20),(2,33,41)]
              for t,f,blocked in frames(VIDEO/f'{p}.mp4',start,end) if not blocked}
    keys = list(images)
    feats = [features(f,"SIFT") for f in images.values()]
    edges = []
    for i in range(len(keys)):
        for j in range(i):
            if i-j>3 and (i%4 or j%4):
                continue
            hit = shift(feats[i],feats[j],"SIFT")
            if hit is not None:
                v,pts = hit
                edges.append((len(pts),j,i,v))
    # 最大支持度优先连接，窗口遮挡处由返程补足
    pos = {keys.index((1,285)):np.zeros(2)}
    for _ in keys:
        options = [(n,a,b,v) for n,a,b,v in edges if (a in pos)!=(b in pos)]
        if not options:
            break
        _,a,b,v = max(options,key=lambda e:e[0])
        if a in pos:
            pos[b] = pos[a]+v
        else:
            pos[a] = pos[b]-v
    return keys,images,pos

# 人工核定的建图帧目标中心，货商被遮挡，按露出的身体估计。
ANCHORS = {"merchant":((1,285),(240,232)), "portal":((2,40),(464,424)),
           "goods":((2,6),(320,209))}

def export():
    keys,images,pos = build()
    # 没有可靠桥接时为货商使用单独图块，不跨图块推算距离。
    goods = keys.index((2,6))
    separate = goods not in pos
    if separate:
        pos[goods] = np.array([-1200,-550])
    origin = np.floor(np.min(list(pos.values()),axis=0))
    pos = {i:np.rint(p-origin).astype(int) for i,p in pos.items()}
    points = {label:(pos[keys.index(k)]+xy).tolist() for label,(k,xy) in ANCHORS.items()}
    points["separate_goods"] = separate
    (OUT/"points.json").write_text(json.dumps(points,indent=2))
    w,h = np.max(list(pos.values()),axis=0)+[640,480]
    canvas = np.zeros((h,w,3),np.uint8)
    quality = np.zeros((h,w),np.float32)
    display = MASK.copy()
    display[151:304,265:382] = 255
    display[418:440,265:475] = 255
    weight = cv.distanceTransform(np.pad(display,1),cv.DIST_L2,3)[1:-1,1:-1]
    refs,db = [],{}
    priority = [keys.index(k) for k,_ in ANCHORS.values()]
    for i in priority+sorted(pos):
        x,y = pos[i]
        f = images[keys[i]]
        region = quality[y:y+480,x:x+640]
        take = weight>region
        region[take] = weight[take]
        canvas[y:y+480,x:x+640][take] = f[take]
        if any(np.linalg.norm(pos[i]-pos[j])<155 for j in refs):
            continue
        refs.append(i)
        for kind in ["SIFT","ORB"]:
            xy,d = features(f,kind)
            name = kind+str(i)
            db[name],db[name+"d"] = xy+pos[i].astype('f'),d
    g = cv.cvtColor(images[keys[goods]],cv.COLOR_BGR2GRAY)
    xy = np.array([[405,180],[375,303]])
    db["patches"] = np.stack([g[y:y+48,x:x+48] for x,y in xy])
    db["patch_xy"] = xy+pos[goods]
    np.savez_compressed(OUT/"features.npz",**db)
    for name in ANCHORS:
        x,y = points[name]
        cv.circle(canvas,(x,y),14,(40,60,255),3)
        cv.putText(canvas,name,(x-40,y-20),0,.7,(255,255,255),2)
    cv.imencode(".png",canvas)[1].tofile(str(OUT/"map.png"))
    print(len(pos),len(keys),len(refs),points)

if __name__=="__main__":
    export()
