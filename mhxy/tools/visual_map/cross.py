"""独立旧录像回测，并记录两个坐标系之间的候选平移。"""
import csv
from atlas import BASE,CACHE,read,cv
from clean_check import NEW,CoordinateGPS

def run():
    cv.setNumThreads(3)
    last=None
    with (BASE/'results.csv').open() as source,(NEW/'cross.csv').open('w',newline='') as dest:
        writer=csv.writer(dest)
        writer.writerow('scene frame part x y matches gx gy inliers'.split())
        for row in csv.DictReader(source):
            scene=row['scene']
            if not (NEW/scene/'features.npz').exists():continue
            if scene!=last:
                gps=CoordinateGPS(scene)
                last=scene
            h=gps.locate(read(CACHE/(row['frame']+'.png')))
            writer.writerow(list(row.values())[:6]+([*h[0],h[1]] if h else ['','',0]))

if __name__=='__main__':run()
