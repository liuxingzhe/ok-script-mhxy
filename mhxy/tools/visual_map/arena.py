if __package__:
    from .gps import FRAMES,read,cv,np
else:
    from gps import FRAMES,read,cv,np
class Arena:
    """对照录像中的战斗地板，多块背景一致时暂停定位。"""
    def __init__(self):
        self.refs=[]
        for key in ('2_2_004896','2_3_001824'):
            path=FRAMES/(key+'.png')
            if path.exists():
                self.refs.append(cv.cvtColor(read(path),cv.COLOR_BGR2GRAY)[100:400,80:560])

    def matches(self,f):
        roi=cv.cvtColor(f,cv.COLOR_BGR2GRAY)[100:400,80:560]
        return any((cv.absdiff(roi,ref)<9).mean()>.35 for ref in self.refs)
