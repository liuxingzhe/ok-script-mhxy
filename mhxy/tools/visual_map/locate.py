"""地府录像实验。地图坐标为场景像素，定位返回视口左上角，不假定角色居中。"""
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT.parent))
from mhxy.core.vision.window import window_hits

OUT = Path(__file__).resolve().parent / "output"
VIDEO = ROOT / "video"
if not __package__:
    cv.setNumThreads(4)
    cv.setRNGSeed(7)
MASK = np.full((480,640),255,np.uint8)
for x,y,r,b in [(0,0,148,166),(403,0,640,65),(476,99,640,420),
                (0,418,640,480),(0,315,265,480),(265,151,382,304)]:
    MASK[y:b,x:r] = 0
ENGINES = {"SIFT":cv.SIFT_create(nfeatures=1300,contrastThreshold=.018),
           "ORB":cv.ORB_create(nfeatures=1500,fastThreshold=10)}

def frames(path, start, end, step=6):
    cap = cv.VideoCapture(str(path))
    try:
        if cap.get(5)!=24 or (cap.get(3),cap.get(4))!=(640,480):
            raise ValueError(path)
        cap.set(1,start*24)
        for n in range(start*24,end*24):
            if not cap.grab():
                raise EOFError(path)
            if n % step == 0:
                ok,f = cap.retrieve()
                if not ok:
                    raise ValueError(n)
                yield n/24, f, bool(window_hits(f))
    finally:
        cap.release()

def features(f, kind):
    kp,d = ENGINES[kind].detectAndCompute(cv.cvtColor(f,cv.COLOR_BGR2GRAY),MASK)
    return np.float32([p.pt for p in kp]), d

def shift(q, ref, kind, index=None):
    """固定缩放的二维平移。对位移做一致性投票，剔除集中在单一小物件上的匹配。"""
    xy,d = q
    uv,e = ref
    if d is None or e is None or len(e)<2:
        return None
    norm = cv.NORM_L2 if kind=="SIFT" else cv.NORM_HAMMING
    matches = index.knnMatch(d,k=2) if index else cv.BFMatcher(norm).knnMatch(d,e,k=2)
    pairs = [(a.queryIdx,a.trainIdx) for a,b in matches
             if a.distance < .78*b.distance]
    if len(pairs)<7:
        return None
    i,j = np.array(pairs).T
    a = xy[i]
    delta = uv[j]-a
    # 取支持最多的平移，再以中位数精修
    bins,counts = np.unique(np.rint(delta/5),axis=0,return_counts=True)
    v = bins[counts.argmax()]*5
    for tol in (5,3):
        good = (np.abs(delta-v)<=tol).all(axis=1)
        if good.sum()<7:
            return None
        v = np.median(delta[good],axis=0)
    pts = a[good]
    if np.prod(np.ptp(pts,axis=0))<5500 or len(np.unique(pts//64,axis=0))<4:
        return None
    return v,pts

class Locator:
    """按关键帧检索，重复纹理产生相互矛盾的强匹配时拒绝定位。"""
    def __init__(self, kind):
        self.kind = kind
        self.index = None
        with np.load(OUT/'features.npz') as z:
            self.refs = [(z[k],z[k+'d']) for k in z.files if k.startswith(kind) and not k.endswith('d')]

            self.patches = z["patches"]
            self.patch_xy = z["patch_xy"]
        if kind=="SIFT":
            xy,d = (np.vstack(a) for a in zip(*self.refs))
            self.refs = [(xy,d)]
            self.index = cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48))
            self.index.add([d])
            self.index.train()

    def furnace(self,f):
        """货商图块的炉身双锚点，两个独立纹理必须给出一致位移。"""
        g = cv.cvtColor(f,cv.COLOR_BGR2GRAY)
        found = []
        for patch in self.patches:
            _,score,_,p = cv.minMaxLoc(cv.matchTemplate(g,patch,cv.TM_CCOEFF_NORMED))
            if score<.86:
                return None
            found.append(p)
        delta = self.patch_xy-np.array(found)
        if np.linalg.norm(delta[0]-delta[1])<=2:
            return delta.mean(axis=0),np.float32(found)+24

    def locate(self,f):
        q = features(f,self.kind)
        hits = [h for ref in self.refs if (h:=shift(q,ref,self.kind,self.index)) is not None]
        if not hits:
            return self.furnace(f)
        v,pts = max(hits,key=lambda h:len(h[1]))
        if any(len(p)>.6*len(pts) and np.linalg.norm(u-v)>10 for u,p in hits):
            return None
        return v,pts

