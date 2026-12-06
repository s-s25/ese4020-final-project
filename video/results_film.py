import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
PAPER = '#F2F0E9'
INK = '#0F2235'
TEAL = '#287D78'
ORANGE = '#C75730'
BLUE = '#6B859D'
MUTED = '#65717C'
RULE = '#CDD0CB'
WHITE = '#FFFFFF'
DATA = json.loads((Path(__file__).resolve().parent.parent / 'results' / 'compare_test.json').read_text())
AUC = DATA['runs']['day']['metrics']['auc']
X = (350, 940, 1530)
LABELS = ('A week out', 'Morning of', 'Two hours out')
KEYS = ('week', 'morning', 'two')


@lru_cache(maxsize=80)
def font(size, bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Avenir Next.ttc', size, index=0 if bold else 7)


def text(d, xy, s, size=30, color=INK, bold=False, anchor=None):
    d.text(xy, s, fill=color, font=font(size, bold), anchor=anchor)


def ease(v):
    v = max(0, min(1, v))
    return 1 - (1-v)**3


def base(kicker, title, dark=False):
    im = Image.new('RGB', (W, H), INK if dark else PAPER)
    d = ImageDraw.Draw(im)
    fg = PAPER if dark else INK
    text(d, (100, 60), kicker.upper(), 23, TEAL if not dark else '#79BDB2', True)
    text(d, (95, 106), title, 66, fg, True)
    return im, d


def circle(d, x, y, r, color, outline=None, width=1):
    d.ellipse((x-r, y-r, x+r, y+r), fill=color, outline=outline, width=width)


def arrow(d, x1, y1, x2, y2, color, width=4):
    d.line((x1,y1,x2,y2), fill=color, width=width)
    angle=math.atan2(y2-y1,x2-x1)
    points=[(x2,y2)]
    for offset in (-0.5,0.5):
        points.append((x2-19*math.cos(angle+offset), y2-19*math.sin(angle+offset)))
    d.polygon(points,fill=color)


def footer(d, value='2025 reanalysis · 2,319,320 flights · Core 30 airports', dark=False):
    d.line((100, 923, 1820, 923), fill='#385061' if dark else RULE, width=2)
    text(d, (100, 945), value, 23, '#AABBC3' if dark else MUTED)


def line_segment(d, points, amount, color, width=7):
    total=(len(points)-1)*max(0,min(1,amount))
    for i in range(len(points)-1):
        q=max(0,min(1,total-i))
        if q:
            a,b=points[i],points[i+1]
            end=(a[0]+(b[0]-a[0])*q,a[1]+(b[1]-a[1])*q)
            d.line((a,end), fill=color, width=width)
    return total


def model_bars(t, duration):
    im,d=base('Measuring performance', 'How well does the model rank delayed flights?')
    text(d,(100,213),'ROC AUC',29,TEAL,True)
    text(d,(100,256),'Higher values mean better separation.',35)
    x0,x1=655,1765
    def xp(v): return x0+(v-.5)/.35*(x1-x0)
    for value in (.5,.6,.7,.8):
        x=xp(value)
        d.line((x,369,x,765),fill=RULE,width=2)
        text(d,(x,804),f'{value:.1f}',25,MUTED,anchor='mm')
    rows=[('Gradient boosting','hgb@two',TEAL),('Random forest','rf@two',BLUE),('Logistic regression','logistic@two',ORANGE)]
    for i,(label,key,color) in enumerate(rows):
        y=416+i*140
        val=AUC['models'][key]['estimate']
        q=ease((t-i*.2)/1.3)
        text(d,(100,y-26),label,37,INK,True)
        d.rounded_rectangle((x0,y-18,max(x0+1,xp(.5+(val-.5)*q)),y+18),radius=4,fill=color)
        text(d,(xp(val)+28,y),f'{val:.3f}',40,color,True,anchor='lm')
    text(d,(100,858),'Two hours before scheduled departure',29,MUTED)
    footer(d)
    return im


def ranking(t, duration):
    im,d=base('What AUC measures', 'Delayed flights should rise in the risk ranking')
    text(d,(100,217),'Compare one delayed flight with one on-time flight.',34,MUTED)
    text(d,(100,310),'PREDICTED RISK',24,TEAL,True)
    arrow(d,190,746,190,391,TEAL,5)
    text(d,(240,397),'Higher',29,TEAL,True)
    text(d,(240,723),'Lower',29,MUTED)
    q=ease(t/1.7)
    top=490-50*q
    bottom=620+20*q
    d.rounded_rectangle((520,top-49,1235,top+49),radius=6,fill=TEAL)
    text(d,(565,top),'Delayed flight',39,WHITE,True,anchor='lm')
    d.rounded_rectangle((520,bottom-49,1235,bottom+49),radius=6,fill='#D9DEDA')
    text(d,(565,bottom),'On-time flight',39,INK,True,anchor='lm')
    text(d,(1350,432),'Higher AUC',39,INK,True)
    text(d,(1350,493),'More often places',30,MUTED)
    text(d,(1350,537),'the delayed flight',30,MUTED)
    text(d,(1350,581),'above the on-time flight.',30,MUTED)
    text(d,(520,782),'AUC 0.5',31,MUTED,True)
    text(d,(520,831),'Chance-level ordering',28,MUTED)
    text(d,(1115,782),'AUC 1.0',31,TEAL,True)
    text(d,(1115,831),'Perfect ordering',28,MUTED)
    footer(d,'Conceptual illustration · ROC AUC measures ranking across delayed / on-time flight pairs')
    return im


def auc(t, duration):
    im,d=base('The information result','The largest gain arrives close to departure')
    left,right,top,bottom=270,1560,300,744
    def yp(v): return bottom-(v-.60)/.22*(bottom-top)
    for value in (.60,.65,.70,.75,.80):
        y=yp(value)
        d.line((left,y,right,y),fill=RULE,width=2)
        text(d,(left-32,y),f'{value:.2f}',25,MUTED,anchor='rm')
    text(d,(100,259),'ROC AUC',24,MUTED,True)
    floor=AUC['models']['floor']['estimate']
    y=yp(floor)
    for xx in range(left,right,20): d.line((xx,y,min(xx+10,right),y),fill='#A4AAA8',width=3)
    text(d,(1585,y),'Route + hour',23,MUTED,anchor='lm')
    # Plot the two comparison models first, keeping boosting in the foreground.
    for model,color in [('logistic',ORANGE),('rf',BLUE),('hgb',TEAL)]:
        pts=[(x,yp(AUC['models'][f'{model}@{key}']['estimate'])) for x,key in zip(X,KEYS)]
        faint={'logistic':'#D8B3A2','rf':'#ADB9C1','hgb':'#85AFA5'}[model]
        line_segment(d,pts,1,faint,5 if model=='hgb' else 3)
        progress=ease(t/max(2,min(duration*.40,7)))
        line_segment(d,pts,progress,color,8 if model=='hgb' else 5)
        for i,(x,y) in enumerate(pts):
            if progress*2 >= i:
                circle(d,x,y,9,color)
                if model=='hgb':
                    text(d,(x,y-34),f"{AUC['models'][f'hgb@{KEYS[i]}']['estimate']:.3f}",40,TEAL,True,anchor='ms')
    for x,label in zip(X,LABELS): text(d,(x,801),label,29,INK,True,anchor='mm')
    for x,label,col in [(330,'Gradient boosting',TEAL),(905,'Random forest',BLUE),(1425,'Logistic regression',ORANGE)]:
        d.line((x-35,866,x-5,866),fill=col,width=7)
        text(d,(x+10,866),label,25,INK,anchor='lm')
    footer(d)
    return im


def gap(t, duration):
    im,d=base('The model result','Boosting’s advantage grows with the information')
    text(d,(100,215),'AUC lead over logistic regression',32,MUTED)
    x0,x1=440,1770
    def xp(v): return x0+v/.06*(x1-x0)
    for value in (0,.01,.02,.03,.04,.05,.06):
        x=xp(value)
        d.line((x,336,x,766),fill=RULE,width=2)
        text(d,(x,802),f'{value:.2f}',25,MUTED,anchor='mm')
    for i,(key,label) in enumerate(zip(KEYS,LABELS)):
        val=AUC['contrasts'][f'flex:{key}:hgb-logistic']['estimate']
        y=385+i*151
        text(d,(100,y),label,33,INK,True,anchor='lm')
        q=ease((t-i*.4)/1.7)
        d.rounded_rectangle((x0,y-25,max(x0+1,xp(val*q)),y+25),radius=5,fill=TEAL)
        text(d,(xp(val)+28,y),f'+{val:.3f}',45,TEAL,True,anchor='lm')
    text(d,(100,851),'Same flights. Same inputs at each cutoff. Different model flexibility.',29,MUTED)
    footer(d)
    return im


def interval(t, duration):
    im,d=base('Uncertainty','The lead widens under both resampling schemes',True)
    contrast='dog:hgb:two-week'
    v=AUC['contrasts'][contrast]
    text(d,(100,227),'+0.036',128,'#83C9BB',True)
    text(d,(665,269),'AUC increase in boosting’s lead',36,PAPER)
    text(d,(665,322),'Two hours out minus a week out',30,'#AABBC3')
    x0,x1=600,1780
    def xp(v):return x0+v/.05*(x1-x0)
    for tick in (0,.01,.02,.03,.04,.05):
        x=xp(tick)
        d.line((x,440,x,736),fill='#2D4658',width=2)
        text(d,(x,779),f'{tick:.2f}',25,'#AABBC3',anchor='mm')
    for i,(run,label) in enumerate([('day','Whole days'),('week','Whole weeks')]):
        row=DATA['runs'][run]['metrics']['auc']['contrasts'][contrast]
        y=503+i*148
        text(d,(100,y-23),label,37,PAPER,True)
        text(d,(100,y+27),f"95% CI  {row['ci_low']:.3f}–{row['ci_high']:.3f}",26,'#AABBC3')
        q=ease((t-i*.5)/1.5)
        a,b=xp(row['ci_low']),xp(row['ci_high'])
        center=xp(row['estimate'])
        d.line((center-(center-a)*q,y,center+(b-center)*q,y),fill='#83C9BB',width=12)
        for x in (a,b):d.line((x,y-17,x,y+17),fill='#83C9BB',width=4)
        circle(d,center,y,12,PAPER)
    text(d,(100,845),'Paired bootstrap · 1,000 resamples · same blocks for every model',28,'#CBD8DA')
    footer(d,'2025 reanalysis · Difference of AUC gaps · Entire days or weeks resampled',True)
    return im


def plane(d,x,y,color,scale=1):
    pts=[(0,-49),(8,-40),(11,-6),(50,18),(50,28),(10,17),(8,46),(24,59),(24,66),(0,60),(-24,66),(-24,59),(-8,46),(-10,17),(-50,28),(-50,18),(-11,-6),(-8,-40)]
    d.polygon([(x+a*scale,y+b*scale) for a,b in pts],fill=color)


def limits(t,duration):
    im,d=base('Interpreting the two-hour result','Historical aircraft assignments carry a caveat')
    text(d,(100,229),'A late aircraft swap can change which inbound flight enters the model.',32,MUTED)
    y=420
    for x,label in [(260,'Recorded inbound'),(1050,'Scheduled departure'),(1670,'Aircraft that flew')]:
        circle(d,x,y,73,'#E0E6DF')
        plane(d,x,y-5,TEAL,.75)
        text(d,(x,535),label,29,INK,True,anchor='mm')
    arrow(d,350,y,950,y,TEAL,5)
    arrow(d,1150,y,1565,y,TEAL,5)
    # The dotted assignment branch represents a possible post-cutoff reassignment.
    for xx in range(665,1460,24):
        frac=(xx-665)/(1460-665)
        yy=420-90*math.sin(math.pi*frac)
        d.line((xx,yy,xx+11,yy-3),fill=ORANGE,width=4)
    text(d,(1090,292),'Possible late swap',27,ORANGE,True,anchor='mm')
    d.line((100,615,1820,615),fill=RULE,width=2)
    text(d,(100,654),'Matched-inbound check',30,TEAL,True)
    text(d,(100,708),'The main pattern persists in the matched subset.',34,INK)
    text(d,(100,762),'Assignment timing remains uncertain.',30,MUTED)
    text(d,(1070,654),'Two inputs change together',30,TEAL,True)
    text(d,(1070,708),'Refreshed weather',34,INK)
    text(d,(1070,762),'+ inbound aircraft information',34,INK)
    footer(d,'Retrospective 2025 reanalysis · Observed weather at each cutoff')
    return im


def takeaway(t,duration):
    im,d=base('What the results mean','A better warning, with less time to use it',True)
    values=[AUC['models'][f'hgb@{key}']['estimate'] for key in KEYS]
    y=487
    d.line((300,y,1590,y),fill='#385061',width=5)
    q=ease(t/max(2,min(duration*.4,5)))
    d.line((300,y,300+1290*q,y),fill='#83C9BB',width=5)
    for i,(x,label,val) in enumerate(zip((300,945,1590),LABELS,values)):
        circle(d,x,y,15,'#83C9BB' if q>=i*.5 else '#385061')
        text(d,(x,y-107),f'{val:.3f}',78,'#83C9BB',True,anchor='mm')
        text(d,(x,y+89),label,33,PAPER,True,anchor='mm')
    text(d,(300,700),'More time to act',30,'#B6C6CD',anchor='mm')
    text(d,(1590,700),'Stronger ranking',30,'#B6C6CD',anchor='mm')
    arrow(d,590,705,1285,705,'#B6C6CD',3)
    text(d,(100,825),'Gradient boosting · 2025 ROC AUC',28,'#AABBC3')
    footer(d,'Daniel Mendelson & Stephen Schmidt · ESE 4020 · Group MHC',True)
    return im


def render(shot, elapsed, duration):
    return {'ranking':ranking,'model_bars':model_bars,'auc':auc,'gap':gap,'interval':interval,'limits':limits,'takeaway':takeaway}[shot](elapsed,duration)
