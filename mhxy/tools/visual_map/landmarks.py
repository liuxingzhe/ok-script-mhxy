"""离线从同图标注和地图名定位 NPC，保留各图块的独立坐标。"""
import hashlib
import csv
from collections import defaultdict, Counter
from atlas import ROOT, MAPS, IDS, BASE, read, cv, np, json
from gps import NEW, GPS, CoordinateGPS
from mhxy.core.vision.scene import map_label
from mhxy.core.vision.templates import template_group

POINTS = {p['id']:p for m in MAPS for p in m['points']}
SAMPLES = NEW/'samples.json'


def scan():
    directory = ROOT/'train/annotation'
    areas = defaultdict(set)
    counts = Counter()
    font = {k:(im>127).astype('uint8') for k,im in template_group('maps/names').items()}
    for path in (directory/'terrain').glob('*.json'):
        image = path.with_suffix('.png')
        if not image.exists():continue
        labels = {a['label'] for a in json.loads(path.read_text('utf-8-sig'))['shapes']}
        counts.update(labels)
        areas[hashlib.sha256(image.read_bytes()).digest()].update(labels)
    groups = defaultdict(list)
    seen = set()
    for path in sorted((directory/'npc').rglob('*.json')):
        image = path.with_suffix('.png')
        if not image.exists():continue
        data = image.read_bytes()
        key = hashlib.sha256(data).digest()
        if key in seen:continue
        seen.add(key)
        labels = areas.get(key,set())
        header = map_label(cv.imdecode(np.frombuffer(data,np.uint8),1),font)
        scene = IDS.get(header[0]) if header else None
        boxes = json.loads(path.read_text('utf-8-sig'))['shapes']
        for b in boxes:
            cls = b['label']
            if sum(x['label']==cls for x in boxes)!=1:continue
            candidates = [pid for pid,p in POINTS.items() if p.get('yolo_class')==cls
                          and (not scene or pid.startswith(scene+'.'))]
            paired = labels.intersection(candidates)
            if len(paired)==1:
                pid = next(iter(paired))
            elif len(candidates)==1 and cls not in ('merchant','portal','station'):
                pid = candidates[0]
            else:continue
            groups[pid].append((image,np.mean(b['points'],axis=0)))
    local = GPS()
    results = defaultdict(list)
    for m in MAPS:
        scene = m['id']
        world = CoordinateGPS(scene) if (NEW/scene/'features.npz').exists() else None
        old = (BASE/scene/'features.npz').exists()
        if old:local.load(scene)
        for p in m['points']:
            pid = p['id']
            items = groups[pid]
            for i in np.linspace(0,len(items)-1,min(12,len(items)),dtype=int):
                image,center = items[i]
                f = read(image)
                h = world.locate(f) if world else None
                if h:results[pid].append(['-1',(h[0]+center).tolist(),image.name])
                h = local.locate(f) if old else None
                if h:results[pid].append([str(h[0]),(h[1]+center).tolist(),image.name])
        print(scene,flush=True)
    guild_refs(results)
    SAMPLES.write_text(json.dumps([counts,{k:len(v) for k,v in groups.items()},results]),'utf8')


def guild_refs(results):
    """帮派到达区共用大框，用已核对的两张原图分别定位车夫和蓝圈。"""
    local = GPS()
    local.load('guild')
    for path,driver,portal in [
        (BASE/'frames/0_1_004440.png',(120,207),(444,372)),
        (ROOT/'train/annotation/terrain/add_6060_82ef21d6.png',(20,225),(350,391)),
    ]:
        if not path.exists():continue
        hit = local.locate(read(path))
        if hit:
            part,origin,_ = hit
            for pid,center in [('guild.driver',driver),('guild.changan_entrance',portal)]:
                results.setdefault(pid,[]).append([str(part),(origin+center).tolist(),path.name])


def cluster(points):
    """至少两张不同原图同意，且相近结果占该图块多数。"""
    a = np.array(points)
    good = np.linalg.norm(a-np.median(a,axis=0),axis=1) <= 24
    if good.sum() >= 2 and good.mean() >= .6:
        return np.rint(np.median(a[good],axis=0)).astype(int).tolist()


def export():
    counts, pairs, samples = json.loads(SAMPLES.read_text('utf8'))
    # 只统计跑商实际使用的步行入口。保留通用地图及原始标注。
    links = json.loads((ROOT/'assets/world_map.json').read_text('utf-8-sig'))['links']
    active = {e['from'] for e in links if e.get('enabled') and e.get('trading_allowed')
              and e['status'] != 'pending'}
    catalog = {}
    with (NEW/'landmarks.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['地点ID','名称','地形标注','可配对原图','配置坐标','世界图实测像素','局部图块','配置偏差(格)','跑商用途'])
        for pid,p in POINTS.items():
            groups = defaultdict(list)
            for part,xy,_ in samples.get(pid,[]):groups[part].append(xy)
            points = {k:v for k,a in groups.items() if (v:=cluster(a)) is not None}
            if points:catalog[pid]=points
            xy = points.get('-1')
            config = p.get('position')
            delta = round(float(np.linalg.norm(np.divide(xy,[20,-20])-config)),1) if xy and config else ''
            usage = '未启用步行入口' if p['type']=='portal' and pid not in active else '地点'
            if pid in active:
                usage = '步行入口' if p['type']=='portal' else '对话传送'
            w.writerow([pid,p['name'],counts.get(pid,0),pairs.get(pid,0),config,xy,
                        ','.join(k for k in points if k!='-1'),delta,usage])
    (NEW/'landmarks.json').write_text(json.dumps(catalog,indent=2),'utf8')
    print(len(catalog),'points')

if __name__=='__main__':
    scan()
    export()
