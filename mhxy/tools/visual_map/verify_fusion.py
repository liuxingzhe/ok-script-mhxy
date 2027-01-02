"""检查跨录像桥面接缝与融合底图的帧回投。相邻帧相关，不作独立准确率。"""
import csv
from sources import DEST,cv,np,json
from fusion import tiles
from locate import features,shift,MASK

def verify():
    z=np.load(DEST/'cache.npz')
    images=dict(zip(map(tuple,z['keys']),z['images']))
    pos=dict(zip(map(tuple,z['keys']),z['pos']))
    MASK[315:418,:265]=255
    MASK[151:304,265:382]=255
    with (DEST/'bridge.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('video4_sec video2_sec dx dy observed_dx observed_dy votes'.split())
        for t in np.arange(42.5,45.1,.5):
            k=(4,t)
            j=min((j for j in pos if j[0]==2),key=lambda j:np.linalg.norm(pos[j]-pos[k]))
            v=pos[k]-pos[j]
            u,n=tiles(images[k],images[j],v)[0]
            w.writerow([t,j[1],*v,*u,n])
            assert np.array_equal(v,u) and n>=8,(t,v,u,n)
    db=np.load(DEST/'features.npz')
    ref=db['xy'],db['des']
    idx=cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=64))
    idx.add([ref[1]]);idx.train()
    for k in [(1,285),(2,6),(2,40),(4,32),(4,43),(4,45),(4,60),(4,74)]:
        hit=shift(features(images[k],'SIFT'),ref,'SIFT',idx)
        print(k, None if not hit else (len(hit[1]),float(np.linalg.norm(hit[0]-pos[k]+db['origin']))))
if __name__=='__main__':verify()
