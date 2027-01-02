"""仅扫描地府实景，按画面去重，保留来源供复查。"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
from locate import cv,np,ROOT,VIDEO,OUT,frames,window_hits
import json

DEST=OUT/'fusion'
def read(p):
    return cv.imdecode(np.frombuffer(p.read_bytes(),np.uint8),1)
def title(f):
    return cv.cvtColor(f[24:42,14:140],cv.COLOR_BGR2GRAY)
def scan():
    DEST.mkdir(exist_ok=True,parents=True)
    ref=title(next(frames(VIDEO/'2.mp4',6,7))[1])
    def one(p):
        f=read(p)
        if f is None or f.shape!=(480,640,3):return
        if cv.matchTemplate(title(f),ref[2:-2,42:84],cv.TM_CCOEFF_NORMED).max()<.78:return
        if window_hits(f):return
        return sha1(f).hexdigest()
    paths=[]
    for root in ['train/annotation/terrain','train/annotation/npc','logs','tests/image/debug/paoshang_shots']:
        paths.extend(sorted((ROOT/root).rglob('*.png')))
    unique={}
    with ThreadPoolExecutor(6) as pool:
        for p,h in zip(paths,pool.map(one,paths)):
            if h:unique.setdefault(h,[]).append(str(p.relative_to(ROOT)))
    print(len(paths),sum(map(len,unique.values())),len(unique))
    (DEST/'sources.json').write_text(json.dumps(list(unique.values()),ensure_ascii=False,indent=1),'utf8')

if __name__=='__main__':
    scan()
