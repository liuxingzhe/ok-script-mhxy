from pathlib import Path
import json,collections
R=Path('mhxy/train')
M=[(r,o) for r in json.loads((R/'reports/manifest.json').read_text('utf8')) for o in r['objects'] if o['point'].endswith(('.station','.boatman'))]
from ultralytics import YOLO
import cv2,numpy as np,hashlib,yaml
from mhxy.config.npc_labels import NPC_IDS
D=R/'dataset/station_tune'
known={hashlib.sha256(p.read_bytes()).hexdigest() for d in [R/'dataset-v3',D] for p in (d/'images/train').glob('*.png')}
names=yaml.safe_load((D/'data.yaml').read_text('utf8'))['names']
def read(p):return cv2.imdecode(np.fromfile(p,np.uint8),1)
samples=[]
for p in sorted((D/'images/val').glob('*.png')):
 targets=[]
 for l in (D/'labels/val'/p.with_suffix('.txt').name).read_text().splitlines():
  if not l:continue
  i,x,y,w,h=map(float,l.split())
  targets.append((names[int(i)],(x-w/2)*640,(y-h/2)*480,(x+w/2)*640,(y+h/2)*480))
 samples.append(('npc',p,targets))
for r,o in M:
 if r['split']!='val':continue
 p=R/'annotation/terrain'/('val_'+r['stem']+'.png')
 if hashlib.sha256(p.read_bytes()).hexdigest() in known: continue
 x,y,w,h=o['box']
 samples.append((o['point'],p,[('station',x,y,x+w,y+h)]))
imgs=[read(p) for _,p,_ in samples]
print('images',len(imgs))
out={}
for path in [R.parent/'assets/models/best-7d200bf3a36b.pt',R/'runs/station_tune/weights/best.pt']:
 model=YOLO(str(path))
 c=collections.defaultdict(lambda:[0,0,0])
 mistakes=[]
 for start in range(0,len(imgs),12):
  for (group,p,targets),rs in zip(samples[start:],model.predict(imgs[start:start+12],conf=.5,device=0,verbose=False)):
   targets=targets.copy()
   for n,*_ in targets:c[n if group=='npc' else group][0]+=1
   for (x,y,r,b),i in zip(rs.boxes.xyxy.tolist(),rs.boxes.cls.tolist()):
    label=rs.names[int(i)];n=NPC_IDS.get(label,label)
    if group!='npc' and n!='station':continue
    key=n if group=='npc' else group
    for t in targets:
     m,u,v,s,a=t
     inter=max(0,min(s,r)-max(u,x))*max(0,min(a,b)-max(v,y))
     if n==m and inter/((s-u)*(a-v)+(r-x)*(b-y)-inter)>=.5:
      c[key][1]+=1;targets.remove(t);break
    else:c[key][2]+=1
   if targets: mistakes.append(p.name)
 print(path,dict(c))
 print('npc',np.sum([v for k,v in c.items() if '.' not in k],0),'stations',np.sum([v for k,v in c.items() if '.' in k],0))
 out[str(path)]={'counts':dict(c),'misses':mistakes}
(R/'runs/station_tune/comparison.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),'utf8')

