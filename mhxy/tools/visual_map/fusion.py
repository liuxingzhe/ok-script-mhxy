"""多源地府拼图。原有定位实验与本输出保持分离。"""
from sources import DEST, ROOT, VIDEO, cv, np, json, read, frames
from locate import MASK, shift, features
from build import ANCHORS

def collect():
    # 地图滚动时角色会偏离中央。保留桥面边缘，由多帧一致性排除动态物体。
    MASK[151:304,265:382]=255
    MASK[315:418,:265]=255
    clips=[(1,275,287),(2,5,20),(2,33,41),(4,23,76)]
    for n,a,b in clips:
        path=VIDEO/f'{n}.mp4' if n!=4 else VIDEO/'长安-奥莱，地府-北俱/4.mp4'
        for t,f,blocked in frames(path,a,b,3):
            if not blocked:
                yield (n,t),f

def register(images):
    keys=list(images)
    feats=[features(f,'SIFT') for f in images.values()]
    edges=[]
    for i,(n,t) in enumerate(keys):
        for j in range(i):
            if i-j>2 and (t%1 or keys[j][1]%1):
                continue
            hit=shift(feats[i],feats[j],'SIFT')
            if hit is None: continue
            v,pts=hit
            if len(pts)>=12:
                edges.append((len(pts),j,i,v.round().astype(int)))
    # 相邻帧串联；跨录像匹配作为独立闭环检查。
    root=keys.index((1,285))
    pos={root:np.zeros(2,dtype=int)}
    for _ in keys:
        options=[e for e in edges if (e[1] in pos)!=(e[2] in pos)]
        if not options:break
        _,a,b,v=max(options,key=lambda e:e[0])
        if a in pos:pos[b]=pos[a]+v
        else:pos[a]=pos[b]-v
    bad=[(keys[a],keys[b],(pos[a]+v-pos[b]).tolist()) for _,a,b,v in edges if a in pos and b in pos and np.linalg.norm(pos[a]+v-pos[b])>3]
    print('connected',len(pos),len(keys),'conflicts',len(bad),bad[:4],flush=True)
    return {keys[i]:p for i,p in pos.items()}

def tiles(f,g,guess):
    from collections import Counter
    votes=Counter()
    x0,y0=map(int,guess)
    for y in range(4,390,40):
        for x in range(5,600,40):
            if not MASK[y+18,x+18]:continue
            l=max(x+x0-25,0);u=max(y+y0-25,0)
            a=g[u:y+y0+61,l:x+x0+61]
            if min(a.shape[:2])<36:continue
            _,v,_,(r,b)=cv.minMaxLoc(cv.matchTemplate(a,f[y:y+36,x:x+36],5))
            if v>.84:votes[(l+r-x,u+b-y)]+=1
    return votes.most_common(3)

def refine(images,pos):
    # 逆着回程逐帧核对桥面，人物队列可能让稀疏特征产生错误位移。
    before=pos.copy()
    for k in sorted(pos,reverse=True):
        n,t=k
        if n!=2 or not 12<=t<16:continue
        j=(n,t+.125)
        votes=tiles(images[k],images[j],before[k]-before[j])
        if not votes or votes[0][1]<10:raise ValueError((k,votes))
        pos[k]=pos[j]+votes[0][0]
    # 货商与桥头不同时露出全景，使用同一炉身的三块纹理连接。
    a,b=(2,6),(2,12.125)
    offsets=[]
    for x,y in [(415,244),(390,280),(400,320)]:
        _,score,_,(u,v)=cv.minMaxLoc(cv.matchTemplate(images[b],images[a][y:y+40,x:x+40],5))
        if score<.85:raise ValueError(score)
        offsets.append((u-x,v-y))
    if len(set(offsets))!=1:raise ValueError(offsets)
    pos[a]=pos[b]+offsets[0]
    return pos

def database(images,pos):
    refs=[]
    used=[]
    for k in [(2,6),(1,285),(2,40)]+list(pos):
        if any(np.linalg.norm(pos[k]-p)<95 for p in used):continue
        xy,d=features(images[k],'SIFT')
        refs.append((xy+pos[k].astype('f'),d))
        used.append(pos[k])
    xy,d=[np.vstack(a) for a in zip(*refs)]
    index=cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48))
    index.add([d]);index.train()
    return (xy,d),index

def supplement(images,pos):
    ref,index=database(images,pos)
    def add(k,f):
        hit=shift(features(f,'SIFT'),ref,'SIFT',index)
        if hit is None or len(hit[1])<15:return
        p,pts=hit
        if np.prod(np.ptp(pts,axis=0))<15000:return
        images[k]=f
        pos[k]=p.round().astype(int)
    for k in list(images):
        if k not in pos:add(k,images[k])
    paths=json.loads((DEST/'sources.json').read_text('utf8'))
    for i,items in enumerate(paths):
        add((0,i),read(ROOT/items[0]))
    print("aligned",len(pos),"history",sum(n==0 for n,t in pos),flush=True)
    return paths

def other_bridge(images,pos):
    # 用另一票反向过桥的画面独立计算，不依赖第一票桥面位移。
    segment={ (4,t):f for t,f,b in frames(VIDEO/'长安-奥莱，地府-北俱/4.mp4',42,46,3) if not b}
    images.update(segment)
    p=(4,45)
    match=tiles(images[p],images[2,6],(0,100))
    print("second anchor",match,flush=True)
    if not match or match[0][1]<6:raise ValueError(match)
    pos[p]=pos[2,6]+match[0][0]
    for k in sorted(segment,reverse=True):
        if k>=p:continue
        guesses=[tiles(images[k],images[p],(d,12)) for d in [-12,14]]
        v,count=max((row for result in guesses for row in result),key=lambda r:r[1])
        if count<10:raise ValueError((k,count))
        pos[k]=pos[p]+v
        p=k
    print("bridge start",pos[p],flush=True)

def extend_north(pos,paths):
    # 孟婆北侧连续历史帧，仅对静态岩壁进行跨帧校验，不猜传送触发点。
    names=['win1_20261221_205359_362.png','win1_20261221_205402_429.png']
    ids=[next((i for i,items in enumerate(paths) if any(p.endswith(name) for p in items)),None) for name in names]
    if None in ids or (0,ids[0]) not in pos:return
    a,b=[read(ROOT/paths[i][0]) for i in ids]
    offsets=[]
    for x,y in [(5,380),(65,380),(120,340),(160,405)]:
        _,score,_,(u,v)=cv.minMaxLoc(cv.matchTemplate(a[:210],b[y:y+37,x:x+48],5))
        if score<.92:return
        offsets.append((u-x,v-y))
    if len(set(offsets))==1:
        pos[0,ids[1]]=pos[0,ids[0]]+offsets[0]

def prepare():
    from sources import scan
    from render import render
    DEST.mkdir(exist_ok=True,parents=True)
    if not (DEST/'sources.json').exists():scan()
    images=dict(collect())
    pos=register(images)
    refine(images,pos)
    other_bridge(images,pos)
    # 保留配准帧用于重绘。未确认位置的帧不进入底图。
    np.savez(DEST/'cache.npz',keys=np.array(list(pos)),pos=np.array(list(pos.values())),
             images=np.array([images[k] for k in pos]))
    selected={k:images[k] for k in pos}
    paths=supplement(selected,pos)
    extend_north(pos,paths)
    (DEST/'positions.json').write_text(json.dumps([[*k,*map(int,p)] for k,p in pos.items()]))
    render()

if __name__=='__main__':prepare()

