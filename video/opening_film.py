import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
NAVY = '#101D2B'
PAPER = '#F3F0E8'
TEAL = '#3CBAAE'
AMBER = '#E9B66B'
MUTED = '#A2B0BA'
LINE = '#30404E'
NETWORK = json.loads(Path(__file__).with_name('network.json').read_text())


@lru_cache
def font(size, weight='regular'):
    return ImageFont.truetype('/System/Library/Fonts/Avenir Next.ttc', size,
                              index={'regular': 7, 'medium': 5, 'bold': 0}[weight])


def text(d, xy, value, size, color=PAPER, weight='regular', anchor=None):
    d.text(xy, value, fill=color, font=font(size, weight), anchor=anchor)


def ease(v):
    v = max(0, min(1, v))
    return 1 - (1-v)**3


def heading(d, eyebrow, title, light=False):
    ink, soft = (NAVY, '#64707A') if light else (PAPER, MUTED)
    text(d, (104, 86), eyebrow.upper(), 24, soft, 'medium')
    text(d, (99, 137), title, 66, ink, 'bold')


def rule(d, y=251, light=False):
    d.line((104, y, 1816, y), fill='#CFD2CC' if light else LINE, width=2)


def point(d, x, y, color=TEAL, radius=8):
    d.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)


def progress_clock(d, selected, top=377):
    xs = [155, 692, 1229, 1764]
    labels = ['7 days before', 'Morning of departure', '2 hours before', 'Departure']
    d.line((xs[0], top, xs[-1], top), fill=LINE, width=3)
    if selected > 0:
        d.line((xs[0], top, xs[selected], top), fill=TEAL, width=5)
    for i, (x, label) in enumerate(zip(xs, labels)):
        color = TEAL if i == selected else MUTED
        point(d, x, top, color, 10 if i == selected else 6)
        text(d, (x, top-46), label, 27, color, 'medium', 'ms')
    d.line((xs[selected], top+27, xs[selected], top+97), fill=TEAL, width=2)


def weather(d, x, y, active, phase):
    color = TEAL if active else LINE
    for dx, dy, r in [(24, 24, 22), (55, 9, 32), (88, 25, 24)]:
        d.ellipse((x+dx-r, y+dy-r, x+dx+r, y+dy+r), fill=color)
    d.rounded_rectangle((x+2, y+23, x+113, y+45), radius=13, fill=color)
    if active:
        for dx in [24, 55, 86]:
            offset = (phase*24+dx)%28
            d.line((x+dx+5, y+61+offset, x+dx-2, y+74+offset), fill=color, width=4)


def render(shot, elapsed, duration):
    t = max(0, elapsed)
    p = ease(t/1.6)
    light = shot in ('target', 'validation')
    im = Image.new('RGB', (W, H), PAPER if light else NAVY)
    d = ImageDraw.Draw(im)
    if shot == 'connection':
        text(d, (104, 104), 'A WEEK FROM NOW', 27, TEAL, 'medium')
        text(d, (96, 205), 'Will you make', 108, PAPER, 'bold')
        text(d, (96, 328), 'the connection?', 108, PAPER, 'bold')
        text(d, (104, 505), 'An earlier warning gives you time to act.', 38, MUTED)
        y = 734
        d.line((120, y, 1796, y), fill=LINE, width=3)
        d.line((120, y, 120+1676*p, y), fill=TEAL, width=4)
        point(d, 120, y, TEAL, 12)
        point(d, 1300, y, TEAL, 12)
        point(d, 1796, y, AMBER, 12)
        text(d, (120, y+48), 'Your departure', 29, MUTED)
        text(d, (1300, y+48), 'Arrival', 29, MUTED, anchor='ms')
        text(d, (1796, y+48), 'Connection', 29, AMBER, anchor='rs')
        text(d, (1550, y-54), 'Time between flights', 27, AMBER, anchor='ms')
        d.line((1318, y-20, 1778, y-20), fill=AMBER, width=2)
        text(d, (104, 937), 'ILLUSTRATIVE JOURNEY', 20, MUTED, 'medium')
    elif shot == 'target':
        heading(d, 'The outcome', 'What counts as a delay?', True)
        rule(d, light=True)
        text(d, (96, 314), '15', 250, NAVY, 'bold')
        text(d, (420, 461), 'minutes', 65, NAVY, 'medium')
        text(d, (108, 613), 'Arrival at least 15 minutes late', 49, NAVY, 'bold')
        text(d, (108, 702), 'Relative to the scheduled arrival time', 32, '#64707A')
        x, y, r = 1480, 509, 166
        d.ellipse((x-r, y-r, x+r, y+r), outline='#CCD0CA', width=5)
        for i in range(60):
            a = i*math.pi/30-math.pi/2
            r0 = r-21 if i%5 == 0 else r-11
            d.line((x+r0*math.cos(a), y+r0*math.sin(a), x+(r-4)*math.cos(a), y+(r-4)*math.sin(a)), fill='#9DA8A4', width=3)
        d.arc((x-r+10,y-r+10,x+r-10,y+r-10), -90, -90+90*p, fill=TEAL, width=17)
        d.line((x,y,x,y-114), fill=NAVY, width=7)
        a = -math.pi/2+math.pi/2*p
        d.line((x,y,x+108*math.cos(a),y+108*math.sin(a)), fill=TEAL, width=7)
        point(d, x, y, NAVY, 10)
        text(d, (1480, 737), '2025 delay rate', 29, '#64707A', anchor='ms')
        text(d, (1480, 790), '23.9%', 64, NAVY, 'bold', 'ms')
        text(d, (108, 941), 'Cancelled and diverted flights excluded', 24, '#64707A')
    elif shot in ('week', 'day', 'hours'):
        idx = ('week', 'day', 'hours').index(shot)
        titles = ['A week before departure', 'The morning of departure', 'Two hours before departure']
        heading(d, 'The information available', titles[idx])
        rule(d)
        progress_clock(d, idx)
        cols = [(110, 'Schedule', ['Route and airline', 'Scheduled departure', 'Calendar and distance']),
                (690, 'Weather observations', ['Both airports', 'Latest report before cutoff', 'Observed conditions']),
                (1270, 'Incoming aircraft', ['Status at the cutoff', 'Delay so far', 'Scheduled turn time'])]
        for j, (x, title, lines) in enumerate(cols):
            active = j <= idx
            color = PAPER if active else '#62717E'
            d.line((x, 529, x+490, 529), fill=TEAL if active else LINE, width=5 if active else 2)
            text(d, (x, 570), title, 36, color, 'bold')
            for k, line in enumerate(lines):
                text(d, (x, 648+k*49), line, 28, MUTED if active else '#586978')
            if j == 1:
                weather(d, x+350, 803, active, t)
            if j == 0 and active:
                for n in range(5):
                    d.line((x+5, 828+n*12, x+140-(n%2)*34, 828+n*12), fill=LINE, width=4)
            if j == 2 and active:
                text(d, (x, 836), '+ refreshed weather', 29, AMBER, 'medium')
        footer = ['7 inputs', '19 inputs', '23 inputs'][idx]
        text(d, (104, 947), footer, 25, TEAL, 'medium')
        if idx > 0:
            text(d, (1816, 947), 'Events strictly before the prediction cutoff', 25, MUTED, anchor='rs')
    elif shot == 'network':
        heading(d, 'The sample', 'The same flights. A changing information set.')
        rule(d)
        text(d, (101, 328), '2,319,320', 99, PAPER, 'bold')
        text(d, (110, 455), 'flights evaluated in 2025', 34, MUTED)
        text(d, (105, 571), '30', 124, TEAL, 'bold')
        text(d, (110, 731), 'major U.S. airports', 34, MUTED)
        def xy(code):
            lat, lon = NETWORK['nodes'][code]
            return 780+(lon+124.5)/57*994, 827-(lat-24)/26*450
        for lat in [25, 30, 35, 40, 45]:
            y = 827-(lat-24)/26*450
            d.line((786,y,1814,y), fill='#1B2C3B', width=1)
        for lon in [-120,-110,-100,-90,-80,-70]:
            x = 780+(lon+124.5)/57*994
            d.line((x,371,x,843), fill='#1B2C3B', width=1)
        visible_routes = [(a,b) for a,b in NETWORK['routes'] if a != 'HNL' and b != 'HNL']
        for i, (a,b) in enumerate(visible_routes):
            ax,ay = xy(a)
            bx,by = xy(b)
            q = ease(t/2-i*.009)
            mx,my = (ax+bx)/2,(ay+by)/2-40
            pts=[]
            for step in range(max(2,int(32*q))):
                u = q*step/max(1,int(32*q)-1)
                pts.append(((1-u)**2*ax+2*(1-u)*u*mx+u*u*bx,(1-u)**2*ay+2*(1-u)*u*my+u*u*by))
            if q>0:
                d.line(pts, fill='#28515A', width=2)
        labels={'SEA':(-14,-28),'SFO':(-40,-25),'LAX':(-25,21),'DEN':(-5,-31),'DFW':(-10,24),'ORD':(-20,-30),'ATL':(4,24),'MIA':(10,18),'JFK':(10,23),'BOS':(10,-23),'MSP':(-12,-29)}
        for code in NETWORK['nodes']:
            if code == 'HNL':
                continue
            x,y=xy(code)
            point(d,x,y,TEAL,5)
            if code in labels:
                dx,dy=labels[code]
                text(d,(x+dx,y+dy),code,22,PAPER,'medium')
        d.rectangle((801,869,1041,954),outline=LINE,width=2)
        point(d,831,909,TEAL,5)
        text(d,(851,890),'HNL',24,PAPER,'medium')
        text(d,(851,925),'Hawaii inset',18,MUTED)
        text(d,(1816,950),f'{len(visible_routes)} busiest mainland airport pairs shown',23,MUTED,anchor='rs')
    elif shot == 'validation':
        heading(d, 'The evaluation', 'Learn in 2024. Evaluate in 2025.', True)
        rule(d,light=True)
        d.line((112,406,1804,406),fill='#CCD0CA',width=3)
        for i in range(52):
            x=112+i*19
            color=['#245E68','#83B4AD','#4C8F8D','#ADBFB2','#568E9A'][i%5]
            d.rectangle((x,356,x+13,456),fill=color)
        text(d,(104,502),'2024',64,NAVY,'bold')
        text(d,(108,598),'Five validation folds',36,NAVY,'bold')
        text(d,(108,654),'Entire weeks stay together',30,'#64707A')
        text(d,(108,711),'Same folds for every model',30,'#64707A')
        text(d,(108,772),'Week-grouped folds · schematic',23,'#64707A')
        d.line((1170,320,1170,802),fill='#CCD0CA',width=2)
        d.rectangle((1283,356,1804,456),fill=TEAL)
        text(d,(1275,502),'2025',64,NAVY,'bold')
        text(d,(1279,598),'2,319,320 flights',36,NAVY,'bold')
        text(d,(1279,654),'Identical evaluation rows',30,'#64707A')
        text(d,(1279,711),'Across models and horizons',30,'#64707A')
        text(d,(108,927),'Model settings selected using 2024 data',26,'#64707A')
        text(d,(1804,927),'Corrected 2025 reanalysis',26,'#64707A',anchor='rs')
    elif shot == 'models':
        heading(d, 'The comparison', 'What does a more flexible model add?')
        rule(d)
        names=['Logistic regression','Random forest','Gradient boosting']
        colors=['#EC9874','#9BB2C7','#64C8B9']
        for i,(name,color) in enumerate(zip(names,colors)):
            x=110+i*583
            layer=Image.new('RGBA',(W,H),(0,0,0,0))
            ld=ImageDraw.Draw(layer)
            text(ld,(x,329),name,39,color,'bold')
            ld.line((x,407,x+490,407),fill=LINE,width=2)
            if i == 0:
                text(ld,(x,449),'Ridge / lasso',44,PAPER,'bold')
                text(ld,(x,519),'Penalized linear model',29,MUTED)
                text(ld,(x,625),'Course baseline',29,color,'medium')
            elif i == 1:
                text(ld,(x,449),'200 trees',44,PAPER,'bold')
                text(ld,(x,519),'Averaged tree predictions',29,MUTED)
                text(ld,(x,625),'20 configurations',35,color,'bold')
                text(ld,(x,676),'at every cutoff',29,MUTED)
            else:
                text(ld,(x,449),'Histogram-based trees',35,PAPER,'bold')
                text(ld,(x,519),'Sequential boosting',29,MUTED)
                text(ld,(x,625),'20 configurations',35,color,'bold')
                text(ld,(x,676),'at every cutoff',29,MUTED)
            opacity=ease((t-[1.35,3.25,4.25][i])/.45)
            layer.putalpha(layer.getchannel('A').point(lambda a:round(a*opacity)))
            im.paste(layer,(0,0),layer)
        d=ImageDraw.Draw(im)
        text(d,(110,777),'Same training rows and validation folds',33,PAPER,'medium')
        d.line((110,842,1804,842),fill=LINE,width=2)
        if t >= 6:
            text(d,(110,883),'Historical benchmark',30,AMBER,'bold')
            text(d,(620,883),'Each route and hour’s past delay rate',32,MUTED)
    else:
        raise ValueError(f'Unknown opening shot {shot}')
    return im
