"""只读双屏监控，使用 GPS 当前帧的定位结果，不重复匹配。"""
from PIL import Image, ImageDraw, ImageFont
from atlas import MAPS, read, cv, np
from layer import MapLayer, CYAN, GOLD, WHITE
from dual import NEW, FRAMES, DualGPS, GPS

NAMES = {item['id']: item['name'] for m in MAPS for item in [m, *m['points']]}
SIZE = (1160, 570)


class Monitor:
    def __init__(self):
        self.gps = DualGPS() if (NEW/'links.json').exists() else GPS()
        self.font = ImageFont.truetype('msyh.ttc', 17)
        self.small = ImageFont.truetype('msyh.ttc', 15)
        self.layer = MapLayer()

    def render(self, frame, scene, target, pause=''):
        gps = self.gps
        canvas = np.full((570,1160,3), (36,27,21), np.uint8)
        canvas[:480,:640] = frame
        status, coord, distance, mode = pause or '未定位', '—', '—', ''
        hint = '等待画面定位'
        if pause:
            gps.trail.clear()
            hit = None
        else:
            _, hit, foot, d = gps.draw(frame,scene,target)
        if hit:
            part, pos, n = hit
            mode = ('地图坐标' if part == -1 else f'局部图块 {part}') + f'    匹配点 {n}'
            status = '人物未识别' if foot is None else '已定位'
            goal = gps.points.get(target,{}).get(str(part))
            hint = '目标未在当前图块标定' if goal is None else ''
            if foot is not None:
                p = pos+foot
                coord = f'约 ({p[0]/20:.1f}, {-p[1]/20:.1f})' if part == -1 else f'局部 ({p[0]}, {p[1]}) px'
                cv.circle(canvas[:480,:640],tuple(foot),8,CYAN,2,cv.LINE_AA)
                if goal is not None:
                    distance = f'约 {d/20:.1f} 格' if part == -1 else f'{d} px'
                    cv.arrowedLine(canvas[:480,:640],tuple(foot),tuple(goal-pos),GOLD,2,cv.LINE_AA,tipLength=.06)
            tile = self.layer.draw(scene, part, pos, p if foot is not None else None, goal, gps.trail, gps.points)
            if tile is None:
                hint = '缺少底图'
            else:
                canvas[57:427,650:1150] = tile
        img = Image.fromarray(cv.cvtColor(canvas,cv.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        draw.text((658,15),NAMES.get(scene,'等待地图'),WHITE[::-1],self.font)
        draw.text((1140,17),mode,'#a6bbca',self.small,anchor='ra')
        for x,label,color in [(662,'● 人物与轨迹',CYAN),(815,'◇ 目标',GOLD),(930,'□ 当前视野',WHITE)]:
            draw.text((x,441),label,color[::-1],self.small)
        draw.line((0,480,1160,480),'#394757')
        for x,title,value in [(18,'定位状态',status),(310,'人物位置',coord),(605,'目标',NAMES.get(target,target)),(900,'直线距离',distance)]:
            draw.text((x,493),title,'#9bb0bf',self.small)
            draw.text((x,521),value,WHITE[::-1],self.font)
        if hint:
            draw.text((900,542) if hit else (795,231),hint,'#ffd886',self.small)
        return cv.cvtColor(np.asarray(img),cv.COLOR_RGB2BGR)


def demo(target):
    """仅回放目标所在地图，连续采样，跳过的片段不连线。"""
    import json
    from arena import Arena
    monitor, arena = Monitor(), Arena()
    last = None
    writer = cv.VideoWriter(str(NEW/'monitor.mp4'),cv.VideoWriter_fourcc(*'mp4v'),4,SIZE)
    if not writer.isOpened():
        raise OSError('无法打开监控回放')
    count = 0
    try:
        for scene,key in json.loads((NEW/'frames.json').read_text()):
            if not target.startswith(scene+'.'):
                continue
            clip,index = key.rsplit('_',1)
            if last != (clip,int(index)-12):
                monitor.gps.trail.clear()
            last = clip,int(index)
            f = read(FRAMES/(key+'.png'))
            out = monitor.render(f,scene,target,'战斗暂停' if arena.matches(f) else '')
            writer.write(out)
            count += 1
            if key=='2_1_003648' and target=='diyu.merchant':
                cv.imencode('.jpg',out)[1].tofile(str(NEW/'monitor.jpg'))
    finally:
        writer.release()
    if not count:
        raise ValueError(f'没有 {target} 对应的录像')
    print(count,NEW/'monitor.mp4')
