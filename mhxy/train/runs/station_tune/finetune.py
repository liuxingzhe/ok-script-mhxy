from pathlib import Path
import json,collections
R=Path('mhxy/train')
M=[(r,o) for r in json.loads((R/'reports/manifest.json').read_text('utf8')) for o in r['objects'] if o['point'].endswith(('.station','.boatman'))]
from ultralytics import YOLO
import hashlib,shutil,yaml
R=R.resolve()
src=R/'dataset/npc'
D=R/'dataset/station_tune'
D.mkdir(exist_ok=False)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
seen=set()
for split in ['val','train']:
 for kind in ('images','labels'):(D/kind/split).mkdir(parents=True)
 for p in (src/'images'/split).glob('*.png'):
  seen.add(sha(p))
  shutil.copyfile(p,D/'images'/split/p.name)
  shutil.copyfile(src/'labels'/split/(p.stem+'.txt'),D/'labels'/split/(p.stem+'.txt'))
valhash={r['sha'] for r,o in M if r['split']=='val'}
stats=collections.Counter()
for r,o in M:
 if r['split']!='train' or r['sha'] in seen|valhash or o['evidence']!='成功交互':continue
 p=R/'annotation/terrain'/(r['stem']+'.png')
 if not p.exists() or sha(p) in seen|valhash:continue
 j=R/'annotation/npc'/p.with_suffix('.json').name
 if j.exists() and json.loads(j.read_text('utf-8-sig')).get('flags',{}).get('skip_npc_training'):continue
 x,y,w,h=o['box']
 shutil.copyfile(p,D/'images/train'/p.name)
 (D/'labels/train'/p.with_suffix('.txt').name).write_text(f'10 {(x+w/2)/640} {(y+h/2)/480} {w/640} {h/480}\n')
 stats[o['point']]+=1
 seen.add(sha(p))
config=yaml.safe_load((src/'data.yaml').read_text('utf8'))
config['path']=D.as_posix()
(D/'data.yaml').write_text(yaml.safe_dump(config),'utf8')
files=sorted((D/'images/train').glob('*.png'))
positive=[p for p in files if any(l.startswith('10 ') for l in (D/'labels/train'/p.with_suffix('.txt').name).read_text().splitlines())]
print('extra',stats,'total',len(files),'station',len(positive),flush=True)
for p in positive:
 for folder,ext in [('images','png'),('labels','txt')]:
  f=D/folder/'train'/(p.stem+'.'+ext)
  shutil.copyfile(f,f.with_name('repeat_'+f.name))
model=YOLO(str(R.parent/'assets/models/best.pt'))
model.train(data=str(D/'data.yaml'),project=str(R/'runs'),name='station_tune',exist_ok=False,epochs=10,patience=5,device=0,imgsz=640,batch=16,workers=0,freeze=10,optimizer='AdamW',lr0=.00025,lrf=.1,warmup_epochs=1,fliplr=0,flipud=0,degrees=0,mosaic=0,mixup=0,scale=.12,translate=.035,hsv_h=0,hsv_s=.15,hsv_v=.15,plots=False,save_period=1,cache='ram')
print(model.trainer.best)
