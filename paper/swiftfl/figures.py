"""Render vector figures from measurements.json with ReportLab 4 or newer."""
import json
from pathlib import Path
import reportlab
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
D = json.loads((ROOT/"measurements.json").read_text(encoding="utf-8"))
fonts = Path(reportlab.__file__).parent/"fonts"
for alias, fname in [("R","Vera.ttf"),("B","VeraBd.ttf")]:
    pdfmetrics.registerFont(TTFont(alias, str(fonts/fname)))

INK = "#192b38"
BLUE = "#146c72"
GRAY = "#596978"
GRID = "#cfd7db"
PALE = "#e9eff0"


def start(name, height):
    global c
    c = Canvas(str(OUT/(name+".pdf")), pagesize=(240,height), invariant=1, initialFontName="R")
    c.setAuthor("Anonymous")
    c.setTitle(name)


def label(x,y,txt,sz=8.4,color=INK,bold=False,align='left'):
    font = "B" if bold else "R"
    w = pdfmetrics.stringWidth(txt,font,sz)
    x -= w*dict(left=0,center=.5,right=1)[align]
    assert x >= -.1 and x+w <= 240.1, (x,w,txt)
    c.setFillColor(HexColor(color))
    c.setFont(font,sz)
    c.drawString(x,y,txt)


def line(x,y,a,b,col=INK,lw=.7,dash=()):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(lw)
    c.setDash(dash)
    c.line(x,y,a,b)


def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,y,w,h,fill=1,stroke=0)


def series(points,col,lw=1,dash=()):
    graph = c.beginPath()
    graph.moveTo(*points[0])
    for x,y in points[1:]:
        graph.lineTo(x,y)
    c.setDash(dash)
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(lw)
    c.drawPath(graph)


def barrier():
    start("barrier",133)
    label(1,123,"Round 9",9,bold=True)
    label(239,123,"Seconds since round start",8.3,align='right')
    X = lambda t: 35 + t*1.96
    for t in (0,25,50,75,100):
        line(X(t),15,X(t),110,GRID,.55)
        label(X(t),3,str(t),8,align="center")
    for method,y,name in (("fifo",84,"FIFO"),("adaptive",31,"Adaptive")):
        normal,spec,agg=D['paired'][method][0]['r9']
        label(1,y+21,name,9,bold=True)
        label(238,y+21,f"Aggregate at {agg:.2f} s",8.4,align="right")
        for value,tag,col,b in [(normal,"N (10)",BLUE,y+4),(spec,"S (3)",GRAY,y-10)]:
            label(1,b+2,tag,8)
            rect(X(0),b,X(value)-X(0),11,col)
            label(X(value)-3,b+2.4,f"{value:.2f}",8,"#ffffff",True,"right")
        line(X(agg),y-12,X(agg),y+17,INK,1.5)
    c.save()


def groups():
    start("access",147)
    X = lambda x: 28+(x+20)*9.2
    Y = lambda y: 26+96*y
    for k in (0,25,50,75,100):
        line(28,Y(k/100),235,Y(k/100),GRID,.55)
        label(23,Y(k/100)-2.7,str(k),8,align="right")
    for x in (-20,-15,-10,-5,0,2):
        label(X(x),14,str(x),8,align="center")
    line(X(0),25,X(0),125,INK,.75,(2,2))
    for tag,col,dash in [('5',BLUE,()),('100',INK,(4,2))]:
        diff=D['pooled'][tag]['changes']
        pts=[(28,26)]
        for i,x in enumerate(diff):
            pts.extend([(X(x),Y(i/len(diff))),(X(x),Y((i+1)/len(diff)))])
        pts.append((235,Y(1)))
        series(pts,col,1.45,dash)
    label(1,136,"Cumulative share of normal updates (%)",8.8,bold=True)
    label(132,1,"Adaptive minus FIFO delivery time (s)",8.3,align="center")
    for y,tag,col,dash in [(59,"5 Mbps",BLUE,()),(45,"100 Mbps",INK,(4,2))]:
        line(114,y+3,128,y+3,col,1.4,dash)
        label(132,y,tag,8.4,col)
    c.save()


def reaction():
    start("reaction",159)
    d=D["trace"]
    t0,t1=d["window"]
    left,right=-30,t1-t0+120
    X=lambda t:24+210*(t-left)/(right-left)
    for bottom,height,scale,yticks,title in [
            (95,47,11,(0,5,10),"Oldest queued normal chunk (s)"),
            (27,40,16,(0,5,10,15),"Speculative target share (%)")]:
        Y=lambda v:bottom+v*height/scale
        rect(X(0),bottom,X(t1-t0)-X(0),height,PALE)
        for y in yticks:
            line(24,Y(y),234,Y(y),GRID,.55)
            label(19,Y(y)-2.8,str(y),8,align="right")
        for s in (0,t1-t0):
            line(X(s),bottom,X(s),bottom+height,GRAY,.7,(2,2))
        label(1,bottom+height+5,title,8.6,bold=True)
        if bottom>50:
            pts=[(X(t-t0),Y(v or 0)) for t,v in d['samples']]
            series(pts,INK,1.1)
        else:
            v=next(v for t,v in reversed(d["history"]) if t<=left+t0)
            pts=[(24,Y(v))]
            for t,v in d["history"]:
                if t<=left+t0:continue
                pts.extend([(X(t-t0),pts[-1][1]),(X(t-t0),Y(v))])
            pts.append((234,pts[-1][1]))
            series(pts,BLUE,1.3)
    for t in (-20,0,35,70,100,140,180):
        label(X(t),14,str(t),8,align="center")
    label(131,1,"Time relative to capacity reduction (s)",8.3,align="center")
    c.save()


def progress():
    start("validation",141)
    X=lambda z:25+208*z/5500
    Y=lambda v:27+94*(v-10)/65
    for v in (10,30,50,70):
        line(25,Y(v),234,Y(v),INK if v==70 else GRID,.65,(2,2) if v==70 else ())
        label(20,Y(v)-2.8,str(v),8,align="right")
    for t in (0,1000,2000,3000,4000,5000):
        label(X(t),14,str(t),8,align="center")
    label(130,1,"Elapsed simulated time (s)",8.3,align="center")
    label(1,131,"Validation accuracy (%)",8.8,bold=True)
    for name,col,dash in (("adaptive",BLUE,()),("fedavg",INK,(3,2))):
        trajectories=[run['validation'] for run in D["paired"][name]]
        pts=[(X(sum(t for t,v in group)/3),Y(sum(v for t,v in group)/3)) for group in zip(*trajectories)]
        series(pts,col,1.15,dash)
        for x,y in pts:
            c.setFillColor(HexColor(col))
            if name=="adaptive":c.circle(x,y,2.15,fill=1,stroke=0)
            else:rect(x-1.9,y-1.9,3.8,3.8,col)
    for y,n,col,dash in [(59,"SwiftFL (4 policies)",BLUE,()),(44,"FedAvg",INK,(3,2))]:
        line(126,y+3,140,y+3,col,1.35,dash)
        label(144,y,n,8.1,col)
    label(230,120,"Target 70%",8,align='right')
    c.save()


if __name__ == "__main__":
    barrier()
    groups()
    reaction()
    progress()
