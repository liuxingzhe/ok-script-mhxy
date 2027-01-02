"""生成主图块概览，分别统计匹配覆盖和人工脚点抽查。"""
from atlas import BASE,read,json,cv,np,csv,grouped

# 从回放中可清楚看到双脚或落脚阴影的帧手工选取。坐标以 640x480 原画为准。
FEET = {"1_1_000960":(360,281),"1_1_001776":(287,199),
        "1_1_001896":(263,198),"1_1_002400":(246,246),
        "1_1_002640":(285,270),"1_2_001296":(320,303)}

def report():
    cells=[]
    with (BASE/'results.csv').open() as f:
        rows=list(csv.DictReader(f))
    stats=[]
    for scene,items in grouped().items():
        path=BASE/scene
        if not (path/'layout.json').exists():continue
        layout=json.loads((path/'layout.json').read_text())
        parts=set(v[0] for v in layout.values())
        points=json.loads((path/'points.json').read_text()) if (path/'points.json').exists() else {}
        samples=[r for r in rows if r['scene']==scene]
        valid=[r for r in samples if r['part']!='']
        both=[r for r in valid if r['foot_x']]
        dist=sum(bool(r['distance']) for r in both)
        main=sum(v[0]==0 for v in layout.values())
        stats.append([scene,len(layout),len(parts),main,len(points),len(samples),len(valid),len(both),dist])
        f=read(path/'part_0.jpg')
        cell=np.full((265,380,3),16,np.uint8)
        ratio=min(366/f.shape[1],204/f.shape[0])
        f=cv.resize(f,None,fx=ratio,fy=ratio,interpolation=cv.INTER_AREA)
        h,w=f.shape[:2]
        for target in points.values():
            if '0' in target:cv.circle(f,tuple(np.rint(np.array(target['0'])*ratio).astype(int)),4,(0,205,255),2)
        cell[30:30+h,7:7+w]=f
        cv.putText(cell,scene,(8,21),0,.62,(245,245,245),1,cv.LINE_AA)
        cv.putText(cell,f'{len(parts)} parts   main {main}/{len(layout)}   located {len(valid)}/{len(samples)}',(7,254),0,.45,(170,215,230),1,cv.LINE_AA)
        cells.append(cell)
    with (BASE/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('scene build parts main anchors replay located with_player with_distance'.split())
        writer.writerows(stats)
    while len(cells)%3:cells.append(np.zeros_like(cells[0]))
    cv.imencode('.jpg',np.vstack([np.hstack(cells[i:i+3]) for i in range(0,len(cells),3)]))[1].tofile(str(BASE/'overview.jpg'))
    print('totals',np.sum([s[1:] for s in stats],axis=0))
    print('median/p95 ms',np.percentile([float(r['ms']) for r in rows],[50,95]))
    print('foot check',[(r['frame'],round(float(np.linalg.norm(np.array([int(r['foot_x']),int(r['foot_y'])])-FEET[r['frame']])),1)) for r in rows if r['frame'] in FEET and r['foot_x']])

if __name__=='__main__':report()
