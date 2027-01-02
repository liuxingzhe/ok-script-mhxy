"""从已配准的地府帧重绘，不重跑匹配。"""
from sources import DEST,ROOT,cv,np,json,read
from locate import VIDEO,frames,MASK
from build import ANCHORS

def render():
    paths=json.loads((DEST/'sources.json').read_text('utf8'))
    pos={(n,t):np.array([x,y]) for n,t,x,y in json.loads((DEST/'positions.json').read_text())}
    z=np.load(DEST/'cache.npz')
    images=dict(zip(map(tuple,z['keys']),z['images']))
    images[2,6]=next(frames(VIDEO/'2.mp4',6,7))[1]
    for n,t in pos:
        if n==0:images[n,t]=read(ROOT/paths[int(t)][0])
    origin=np.min(list(pos.values()),axis=0)
    w,h=np.max(list(pos.values()),axis=0)-origin+[640,480]
    canvas=np.zeros((h,w,3),np.uint8)
    density=np.zeros((h,w),np.uint16)
    mask=MASK.copy()
    mask[315:418,:265]=0
    mask[151:304,265:382]=255
    # 避免同位置驻足帧压过移动画面，按视口分桶。
    counts={}
    pieces=[]
    for k,p in pos.items():
        cell=tuple(p//24)
        counts[cell]=counts.get(cell,0)+1
        if counts[cell]>4:continue
        x,y=p-origin
        f=images[k]
        m=mask.copy()
        if k[0]!=0:
            m[315:418,:265]=255
            m[418:447,265:510]=255
        if k[0]==4 and 42<=k[1]<=45:m[270:418,:265]=0
        if k[0]==0:
            m[:158,:160]=0
            if paths[int(k[1])][0].endswith(('205359_362.png','205402_429.png')):
                m[70:420,476:578]=255
                m[100:155,:150]=255
                m[315:420,:265]=255
                m[100:126,580:615]=255
        pieces.append((x,y,f,m))
        density[y:y+480,x:x+640]+=m>0
    # 每个像素只从有观测的画面取颜色，未知区域保留空白。
    for y in range(0,h,96):
        for x in range(0,w,96):
            view=canvas[y:y+96,x:x+96]
            H,W=view.shape[:2]
            patches=[]
            for l,u,f,m in pieces:
                a,b=max(x,l),max(y,u)
                r,d=min(x+W,l+640),min(y+H,u+480)
                if a>=r or b>=d:continue
                patch=np.full((H,W,3),256,np.uint16)
                src=np.s_[b-u:d-u,a-l:r-l]
                cv.copyTo(f[src].astype(np.uint16),m[src],patch[b-y:d-y,a-x:r-x])
                patches.append(patch)
            if patches:
                stack=np.stack(patches)
                stack.sort(axis=0)
                idx=(density[y:y+H,x:x+W]*.43).astype(int)
                view[:]=np.take_along_axis(stack,idx[None,:,:,None],axis=0)[0].astype(np.uint8)
    def save(name,im):cv.imencode('.png',im)[1].tofile(str(DEST/name))
    save('background.png',canvas)
    save('coverage.png',(density>0).astype(np.uint8)*255)
    points={}
    # 只索引有背景支持的区域，绝不拿标记、黑色拼图边缘做特征。
    sift=cv.SIFT_create(nfeatures=14000,contrastThreshold=.02)
    key,des=sift.detectAndCompute(cv.cvtColor(canvas,cv.COLOR_BGR2GRAY),cv.erode((density>=3).astype(np.uint8)*255,np.ones((25,25),np.uint8)))
    np.savez_compressed(DEST/'features.npz',xy=np.float32([p.pt for p in key]),des=des,origin=origin)
    for name,(k,xy) in ANCHORS.items():
        x,y=pos[k]+xy-origin
        points[name]=[int(x),int(y)]
        cv.circle(canvas,(x,y),20,(20,210,255),3,cv.LINE_AA)
        cv.putText(canvas,name,(x-54,y-30),0,.85,(0,0,0),5,cv.LINE_AA)
        cv.putText(canvas,name,(x-54,y-30),0,.85,(20,210,255),2,cv.LINE_AA)
    # 用户确认的轮回司入口截图区域，相对北侧原帧，不作为点击坐标。
    areas={}
    for i,items in enumerate(paths):
        if (0,i) in pos and any(path.endswith('205402_429.png') for path in items):
            x,y=map(int,pos[0,i]-origin+[200,0])
            areas['diyu.lunhuisi_entrance']={'xywh':[x,y,198,125],'click':None}
            cv.rectangle(canvas,(x,y),(x+197,y+124),(20,210,255),3)
            cv.putText(canvas,'lunhuisi',(x,y-12),0,.95,(20,210,255),2,cv.LINE_AA)
            break
    (DEST/'areas.json').write_text(json.dumps(areas,indent=2))
    save('map.png',canvas)
    save('preview.png',cv.resize(canvas,None,fx=.48,fy=.48,interpolation=cv.INTER_AREA))
    (DEST/'points.json').write_text(json.dumps(points,indent=2))
    print(points,len(pieces),np.count_nonzero(density))

if __name__=='__main__':render()
