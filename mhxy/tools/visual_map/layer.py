"""正式监控和离线回放共享的地图投影。"""
if __package__:
    from .gps import MAPS, BASE, NEW, read, cv, np
else:
    from gps import MAPS, BASE, NEW, read, cv, np

CYAN, GOLD, WHITE = (255, 218, 54), (60, 188, 255), (230, 240, 245)


class MapLayer:
    def __init__(self):
        self.key = None

    def background(self, scene, part):
        """地图切换时才读取、缩放底图。局部图块使用自己的像素原点。"""
        if self.key == (scene, part):
            return
        self.origin = np.zeros(2)
        path = BASE/scene/f'part_{part}.jpg'
        if part == -1:
            path = NEW/scene/'map.jpg'
            with np.load(path.with_name('features.npz')) as data:
                self.origin = data['origin']
        self.tile = np.full((370, 500, 3), (21, 16, 13), np.uint8)
        self.key = scene, part
        if not path.exists():
            self.scale = None
            return
        img = read(path)
        h, w = img.shape[:2]
        self.scale = min(500/w, 370/h)
        thumb = cv.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv.INTER_AREA)
        h, w = thumb.shape[:2]
        x, y = (500-w)//2, (370-h)//2
        self.offset = np.array([x,y])
        self.tile[y:y+h,x:x+w] = thumb

    def project(self, p):
        return np.rint((np.asarray(p)-self.origin)*self.scale+self.offset).astype('int32')

    def labels(self, scene, part, points):
        """实测和人工参考点用圆点。配置寻路位置仅作参考，不参与距离计算。"""
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype('msyh.ttc', 13)
        img = Image.fromarray(cv.cvtColor(self.tile, cv.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        occupied = []
        for m in MAPS:
            if m['id'] != scene:
                continue
            for item in m['points']:
                xy = points.get(item['id'],{}).get(str(part))
                reference = xy is None
                if reference:
                    if part != -1 or item.get('position_status') != 'verified' or not item.get('position'):
                        continue
                    xy = np.multiply(item['position'],[20,-20])
                x,y = map(int,self.project(xy))
                if not (0<=x<500 and 0<=y<370):
                    continue
                if reference and self.tile[y,x].max()<30:
                    continue
                color = '#c3c9d5' if reference else '#95f5ad'
                name = item['name']
                w = int(draw.textlength(name,font=font))+6
                l = x+7 if x+w+7<500 else max(0,x-w-7)
                for dy in (-10,11,-31,32,-52,53):
                    t = min(349,max(0,y+dy))
                    if all(l+w<a or l>b or t+19<c or t>d for a,b,c,d in occupied):
                        occupied.append((l,l+w,t,t+19))
                        draw.line((x,y,l if l>x else l+w,t+9),fill=color)
                        draw.rounded_rectangle((l,t,l+w,t+19),3,fill='#142431')
                        draw.text((l+3,t),name,font=font,fill=color)
                        break
                draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2,
                             fill='#142431' if reference else color)
        self.tile = cv.cvtColor(np.asarray(img),cv.COLOR_RGB2BGR)

    def draw(self, scene, part, pos, p, goal, trail, points):
        changed = self.key != (scene, part)
        self.background(scene, part)
        if self.scale is None:
            return None
        if changed:
            self.labels(scene, part, points)
        tile = self.tile.copy()
        cv.rectangle(tile,tuple(self.project(pos)),tuple(self.project(pos+[639,479])),WHITE,1)
        if len(trail)>1:
            cv.polylines(tile,[self.project(list(trail))],False,CYAN,2,cv.LINE_AA)
        if p is not None:
            center = tuple(self.project(p))
            if goal is not None:
                cv.line(tile,center,tuple(self.project(goal)),GOLD,1,cv.LINE_AA)
            cv.circle(tile,center,6,CYAN,-1,cv.LINE_AA)
            cv.circle(tile,center,7,WHITE,1,cv.LINE_AA)
        if goal is not None:
            cv.drawMarker(tile,tuple(self.project(goal)),GOLD,cv.MARKER_DIAMOND,21,3)
        return tile
