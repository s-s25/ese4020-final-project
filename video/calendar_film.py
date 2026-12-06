import datetime as dt
import json
from pathlib import Path

from PIL import Image, ImageDraw

from opening_film import AMBER, MUTED, NAVY, PAPER, ease, heading, rule, text

DATA = json.loads(Path(__file__).with_name('daily-delay-rates.json').read_text())
ROWS = DATA['rows']
START = dt.date(2024, 12, 30)
WEEKDAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']


def color(rate):
    stops = [(0, (27, 53, 65)), (.24, (60, 186, 174)), (.6, (233, 182, 107))]
    rate = max(0, min(.6, rate))
    for i in range(2):
        left, right = stops[i], stops[i+1]
        if rate <= right[0]:
            q = (rate-left[0])/(right[0]-left[0])
            return tuple(round(a+(b-a)*q) for a,b in zip(left[1],right[1]))
    return stops[-1][1]


def render(shot, t, duration):
    if shot != 'calendar':
        raise ValueError(f'Unknown calendar shot {shot}')
    im=Image.new('RGB',(1920,1080),NAVY)
    d=ImageDraw.Draw(im)
    heading(d,'Uncertainty','Why resample whole days?')
    rule(d)
    text(d,(104,289),'2025 observed arrival-delay rates  ·  Core 30 routes  ·  2,319,320 flights',29,MUTED)
    x0,y0,step,cell=230,401,29.5,25
    for i,name in enumerate(WEEKDAYS):
        text(d,(182,y0+i*44+7),name,24,MUTED,anchor='rm')
    for month in range(1,13):
        first=dt.date(2025,month,1)
        col=(first-START).days//7
        text(d,(x0+col*step,y0-54),first.strftime('%b'),25,PAPER,'medium')
    reveal=ease(t/1.8)
    for i,row in enumerate(ROWS):
        date=dt.date.fromisoformat(row['date'])
        delta=(date-START).days
        col,weekday=delta//7,delta%7
        x,y=x0+col*step,y0+weekday*44
        fill=color(row['rate']) if i/365 <= reveal else '#1D2C38'
        d.rounded_rectangle((x,y,x+cell,y+34),radius=3,fill=fill)
    high=dt.date(2025,3,16)
    delta=(high-START).days
    hx,hy=x0+(delta//7)*step,y0+(delta%7)*44
    if t>=1.5:
        d.rounded_rectangle((hx-5,hy-5,hx+cell+5,hy+39),radius=6,outline=PAPER,width=3)
        d.line((hx+cell/2,hy+44,hx+cell/2,740,390,740),fill=AMBER,width=2)
        text(d,(230,761),'16 MAR',26,AMBER,'bold')
        text(d,(385,761),'51.1% delayed among 6,514 flights',28,PAPER)
    text(d,(230,835),'Each square is one day.',30,PAPER,'bold')
    text(d,(230,884),'Flights in a sampled day stay together.',29,MUTED)
    legend_x,legend_y,legend_w=1175,839,600
    for i in range(legend_w):
        d.line((legend_x+i,legend_y,legend_x+i,legend_y+18),fill=color(.6*i/(legend_w-1)))
    for value in [0,.2,.4,.6]:
        x=legend_x+legend_w*value/.6
        text(d,(x,legend_y+53),f'{value:.0%}',23,MUTED,anchor='ms')
    text(d,(legend_x,926),'Arrival delay of at least 15 minutes',24,MUTED)
    return im
