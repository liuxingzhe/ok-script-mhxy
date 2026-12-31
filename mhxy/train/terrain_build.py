"""Build an isolated YOLO detection dataset from confirmed game interactions."""
import hashlib
import json
import csv
import shutil
import sys
from collections import defaultdict, Counter
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent
GAME = ROOT.parent
if not __package__:
    sys.path.insert(0, str(GAME.parent))
from mhxy.config.npc_labels import NPC_IDS

OUT = ROOT / 'terrain_data'
WORLD = json.loads((GAME/'assets/world_map.json').read_text('utf8'))
POINTS = {p['id']: p for m in WORLD['maps'] for p in m['points']
          if p['type'] in ('npc', 'portal')}
MAPS = {m['id']: [m['name'], *m.get('aliases', [])] for m in WORLD['maps']}
NAMES = list(POINTS)
PAD = 220, 160


def resolve(row):
    key = row.get('目标','')
    if not isinstance(key, str) or '.' not in key:
        return None
    area, suffix = key.split('.',1)
    actual = row.get('帧',{}).get('before',{}).get('人物位置')
    if not actual or actual[0] not in MAPS.get(area, []):
        return None
    if key in POINTS:
        return key
    if suffix.endswith('_exit'):
        dest = suffix[:-5]
        options = {link['from'] for link in WORLD['links']
                   if link.get('to_map') == dest and link.get('enabled',True)
                   and link['from'].startswith(area+'.') and link['from'] in POINTS}
        options.update(k for k in POINTS if k == area+'.'+dest+'_entrance')
        if len(options) == 1:
            return options.pop()
    return None


def expand(box, pad=PAD):
    x,y,w,h = box
    if not (0 <= x < x+w <= 640 and 0 <= y < y+h <= 480):
        raise ValueError(box)
    dx,dy = pad
    l,t,r,b = max(0,x-dx),max(0,y-dy),min(640,x+w+dx),min(480,y+h+dy)
    return (l+r)/1280,(t+b)/960,(r-l)/640,(b-t)/480


def split(rows):
    # A whole recording day is atomic. Maximize validation coverage without
    # removing any location's last training example.
    days = {r['group'] for r in rows}
    def quality(day):
        train = {r['point'] for r in rows if r['group'] != day}
        val = [r['point'] for r in rows if r['group'] == day]
        return len(train), len(set(val)&train), -abs(len(val)-len(rows)*.2), day
    if len(days)<2:
        raise ValueError('Need at least two independent recording days')
    return max(days,key=quality)


def build():
    review = defaultdict(list)
    rows, seen = [], set()
    accepted = set()
    for meta in sorted((GAME/'logs').glob('*/**/info.json')):
        if meta.relative_to(GAME/'logs').parts[0] not in ('interactions','screenshots'):
            continue
        item = json.loads(meta.read_text('utf-8-sig'))
        if item.get('目标') == 'dialog':
            continue
        image = meta.with_name('before.png')
        key = resolve(item)
        box = item.get('检测框xywh')
        if not (key and box and image.exists() and item.get('结果')=='成功'
                and item.get('点击状态')=='已发送'):
            review['interactions'].append(str(meta.relative_to(GAME)))
            continue
        try:
            label = expand(box)
        except ValueError:
            review['box'].append(str(meta.relative_to(GAME)))
            continue
        with Image.open(image) as im:
            if im.size != (640,480):
                review['size'].append(str(image.relative_to(GAME)))
                continue
            digest = hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        rows.append(dict(source=str(image.relative_to(GAME)),point=key,box=box,
                         label=label,group=meta.parent.name[:8],id=digest[:20]))
        accepted.add(image)
    val = split(rows)
    mapping = defaultdict(list)
    for key,point in POINTS.items():
        mapping[point["yolo_class"]].append(key)
    for folder in sorted((ROOT/'annotation').glob('npc-v*')):
        for meta in sorted(folder.glob('*.json')):
            image = meta.with_suffix('.png')
            if not image.exists():
                continue
            shapes = json.loads(meta.read_text('utf-8-sig'))['shapes']
            candidates = [s for s in shapes if len(mapping[NPC_IDS.get(s['label'], s['label'])])==1
                          and not s.get('difficult') and s.get('review_status')!='pending'
                          and s.get('shape_type')=='rectangle']
            if len(candidates)!=1:
                continue
            shape = candidates[0]
            xs,ys = zip(*shape['points'])
            box = [min(xs),min(ys),max(xs)-min(xs),max(ys)-min(ys)]
            try:
                label = expand(box)
            except ValueError:
                continue
            with Image.open(image) as im:
                if im.size!=(640,480):
                    continue
                digest = hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            accepted.add(image)
            rows.append(dict(source=str(image.relative_to(GAME)),point=mapping[NPC_IDS.get(shape['label'], shape['label'])][0],
                             box=box,label=label,group=folder.name,id=digest[:20]))
    print('Validation day',val,'unique images',len(rows))
    OUT.mkdir()
    for part in ['train','val']:
        for kind in ['images','labels']:
            (OUT/kind/part).mkdir(parents=True)
    for row in rows:
        part = row['split'] = 'val' if row['group']==val else 'train'
        stem = row['id']
        target = OUT/'images'/part/(stem+'.png')
        shutil.copyfile(GAME/row['source'],target)
        label = str(NAMES.index(row['point']))+' '+' '.join(f'{n:.8f}' for n in row['label'])
        (OUT/'labels'/part/(stem+'.txt')).write_text(label+'\n','utf8')
    (OUT/'data.yaml').write_text(yaml.safe_dump(dict(path=OUT.as_posix(),train='images/train',
        val='images/val',names=NAMES),sort_keys=False),'utf8')
    (OUT/'manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),'utf8')
    for folder in [*sorted((ROOT/'annotation').glob('npc-v*')),GAME/'logs/screenshots',
                   GAME/'tests/image/debug/paoshang_shots']:
        review[folder.name].extend(str(p.relative_to(GAME)) for p in sorted(folder.rglob('*.png')) if p not in accepted)
    (OUT/'review').mkdir()
    for name,paths in review.items():
        (OUT/'review'/(name+'.txt')).write_text('\n'.join(paths),'utf8')
    export_review(rows)
    print(Counter(r['split'] for r in rows),len(set(r['point'] for r in rows)))
    print(Counter(r['point'] for r in rows if r['split']=='val'))


def export_review(rows):
    from html import escape
    page = ['''<!doctype html><meta charset="utf-8"><title>地形标注复核</title>
    <style>body{background:#13202b;color:white;font:16px sans-serif}article{display:inline-block;margin:10px}
    svg{display:block;width:640px}small{display:block;color:#abc}</style>
    <h2>地形标注复核 · 绿色为地形框，橙色为原目标框</h2>''']
    counts = Counter((r['point'],r['split']) for r in rows)
    with (OUT/'coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['地点','名称','训练','验证','状态'])
        for name in NAMES:
            a,b = counts[name,'train'],counts[name,'val']
            writer.writerow([name,POINTS[name]['name'],a,b,
                             '缺样本' if not a else '少于10张训练图' if a<10 else '缺验证' if not b else '有覆盖'])
    for r in sorted(rows,key=lambda r:(r['point'],r['split'])):
        x,y,w,h = r['box']
        cx,cy,bw,bh = r['label']
        l,t,right,bottom = [round(v,4) for v in ((cx-bw/2)*640,(cy-bh/2)*480,
                                                   (cx+bw/2)*640,(cy+bh/2)*480)]
        img = OUT/'images'/r['split']/(r['id']+'.png')
        shape = dict(label=r['point'],points=[[l,t],[right,bottom]],shape_type='rectangle',
                     flags={},group_id=None,description='')
        data = dict(version='5.5.0',flags={},shapes=[shape],imagePath=img.name,
                    imageHeight=480,imageWidth=640,imageData=None)
        img.with_suffix('.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf8')
        page.append(f'''<article>{r["point"]} · {POINTS[r["point"]]["name"]} · {r["split"]}
        <small>{escape(r["source"])}</small>
        <svg viewBox="0 0 640 480"><image href="{img.relative_to(OUT).as_posix()}" width="640" height="480"/>
        <rect x="{l}" y="{t}" width="{right-l}" height="{bottom-t}" stroke="#1fff89" stroke-width="3" fill="none"/>
        <rect x="{x}" y="{y}" width="{w}" height="{h}" stroke="orange" stroke-width="2" fill="none"/>
        </svg><small>{img.name}</small></article>''')
    (OUT/'preview.html').write_text(''.join(page),'utf8')


if __name__=='__main__':
    build()
