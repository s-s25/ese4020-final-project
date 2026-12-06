from functools import lru_cache
from pathlib import Path
import json
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W,H=1920,1080
INK='#102335'
PAPER='#F2F0E9'
TEAL='#287D78'
PALE='#92D6C6'
MUTED='#B7C9D0'
RESULT=json.loads((Path(__file__).resolve().parent.parent / 'results' / 'compare_test.json').read_text())['runs']
SANS='/System/Library/Fonts/Avenir Next.ttc'
SERIF='/System/Library/Fonts/Supplemental/Baskerville.ttc'
MONO='/System/Library/Fonts/Menlo.ttc'

@lru_cache
def f(sz, face):
    paths={'r':(SANS,7),'b':(SANS,0),'m':(SANS,2),'s':(SERIF,0),'i':(SERIF,2),'n':(MONO,0)}
    path,i=paths[face]
    return ImageFont.truetype(path,sz,index=i)

def label(d,x,y,s,size,face='r',fill=PAPER,anchor='la'):
    d.text((x,y),s,font=f(size,face),fill=fill,anchor=anchor)

def eased(t):
    t=max(0,min(1,t))
    return t*t*(3-2*t)

def scrim(bottom, left=0):
    y,x=np.ogrid[:H,:W]
    a=bottom*np.maximum((y/H-.24)/.76,0)**.8 + left*np.maximum(1-x/(W*.9),0)**1.8
    rgba=np.zeros((H,W,4),dtype=np.uint8)
    rgba[:,:,:3]=(8,19,29)
    rgba[:,:,3]=np.minimum(a,236).astype('uint8')
    return Image.fromarray(rgba)

def overlay(style):
    if style=='plain':
        return Image.new('RGBA',(W,H))
    if style=='intro':
        im=scrim(229,15)
        d=ImageDraw.Draw(im)
        label(d,112,640,'ESE 4020   /   UNIVERSITY OF PENNSYLVANIA',25,'m','#E6F0EA')
        label(d,105,684,'How early can you',92,'s')
        label(d,105,782,'see a flight delay coming?',92,'s')
        d.line((112,925,192,925),fill='#8EDBCA',width=4)
        label(d,214,905,'Daniel Mendelson   &   Stephen Schmidt',32,'m')
    elif style=='question':
        im=scrim(179,43)
        d=ImageDraw.Draw(im)
        label(d,110,644,'THE RESEARCH QUESTION',25,'m','#A4E1D3')
        label(d,106,706,'As more information comes in,',70,'s')
        label(d,106,790,'which model makes the most of it?',70,'s')
    elif style=='coupled':
        im=scrim(194,51)
        d=ImageDraw.Draw(im)
        label(d,110,650,'AT THE TWO-HOUR CUTOFF',25,'m','#A4E1D3')
        label(d,106,705,'Updated weather and inbound status',69,'s')
        label(d,106,788,'enter the forecast together.',69,'s')
    elif style=='cutoff':
        im=scrim(202,25)
        d=ImageDraw.Draw(im)
        label(d,107,708,'What was known by then?',76,'s')
        label(d,112,838,'Only reports and flight events recorded before the cutoff enter the model.',37,'m')
    elif style=='weatherpanel':
        im=Image.new('RGBA',(W,H))
        d=ImageDraw.Draw(im)
        d.rectangle((0,0,1110,1080),fill=INK)
        label(d,108,155,'INTERPRETING THE FINAL GAIN',27,'m',PALE)
        label(d,103,263,'Two things change',72,'s')
        label(d,103,351,'at the same time.',72,'s')
        d.line((109,500,965,500),fill='#516672',width=2)
        label(d,110,552,'01',27,'n',PALE)
        label(d,195,538,'Fresher weather observations',37,'m')
        label(d,110,642,'02',27,'n',PALE)
        label(d,195,628,'Incoming aircraft status',37,'m')
        label(d,110,825,'This comparison measures their combined effect.',31,'r',MUTED)
    elif style=='credits_end':
        im=scrim(238,33)
        d=ImageDraw.Draw(im)
        label(d,107,625,'A better warning,',74,'s')
        label(d,107,705,'with less time to use it.',74,'i')
        d.line((112,832,1560,832),fill='#A8BBB7',width=2)
        label(d,111,850,'Daniel Mendelson & Stephen Schmidt    /    ESE 4020',34,'m')
        label(d,111,912,'Data: U.S. Bureau of Transportation Statistics and NOAA     ·     Illustrative footage: Pexels',25)
        label(d,111,950,'Cinematography: German Korb, 8 K, Yunus KARA and Alireza Akhlaghi',25)
    elif style=='handoff':
        im=scrim(185,18)
        d=ImageDraw.Draw(im)
        label(d,110,720,'RESULTS NARRATED BY',26,'m',PALE)
        label(d,106,770,'Stephen Schmidt',76,'s')
    elif style=='coda':
        im=scrim(194,29)
        d=ImageDraw.Draw(im)
        label(d,104,738,'A better warning,',86,'s')
        label(d,104,830,'with less time to use it.',80,'i')
    elif style=='credits':
        im=scrim(245,100)
        d=ImageDraw.Draw(im)
        label(d,111,610,'ESE 4020   /   GROUP MHC',25,'m','#A4E1D3')
        label(d,105,660,'Daniel Mendelson & Stephen Schmidt',63,'s')
        d.line((112,790,1390,790),fill='#AFC2BF',width=2)
        label(d,111,822,'Flight records: U.S. Bureau of Transportation Statistics   ·   Weather: NOAA LCDv2',29,'m')
        label(d,111,879,'Illustrative footage: German Korb, 8 K and Alireza Akhlaghi / Pexels',27)
    else:
        raise ValueError(style)
    return im

def render(shot,t,duration):
    im=Image.new('RGB',(W,H),INK)
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,785,H),fill='#183645')
    d.line((106,126,185,126),fill=PALE,width=6)
    if shot=='baseline':
        key='floor:logistic@week-floor'
        row=RESULT['day']['metrics']['auc']['contrasts'][key]
        label(d,106,164,'THE EARLY BENCHMARK',27,'m',PALE)
        label(d,101,267,'Does the model',68,'s')
        label(d,101,350,'beat route history?',68,'s')
        label(d,106,548,'One week before departure',32,'m')
        label(d,106,605,'Compare logistic regression with',29,'r',MUTED)
        label(d,106,649,'the historical delay rate for the',29,'r',MUTED)
        label(d,106,694,'same route and departure hour.',29,'r',MUTED)
        x0,x1=923,1775
        def x(k):return x0+(k+.005)/.020*(x1-x0)
        label(d,910,181,f"{row['estimate']:+.3f}",118,'b',PALE)
        label(d,920,347,'ROC AUC difference',39,'m')
        label(d,920,443,'95% paired day-bootstrap interval',30,'r',MUTED)
        y=603
        d.line((x0,y,x1,y),fill='#4D626E',width=3)
        for i in (-.005,0,.005,.010,.015):
            xx=x(i)
            d.line((xx,y-13,xx,y+19),fill=MUTED,width=2)
            label(d,xx,y+39,(f'{i:+.3f}' if i else '0').replace('-','−'),24,'n',MUTED,'ma')
        for yy in range(510,704,13):
            d.line((x(0),yy,x(0),yy+7),fill=PAPER,width=2)
        q=eased(t/1.8)
        mid=x(row['estimate'])
        for endpoint in ('ci_low','ci_high'):
            end=mid+(x(row[endpoint])-mid)*q
            d.line((mid,y,end,y),fill=PALE,width=12)
            d.line((end,y-18,end,y+18),fill=PALE,width=4)
        d.ellipse((mid-13,y-13,mid+13,y+13),fill=PAPER)
        label(d,920,787,'The interval crosses zero.',39,'s')
        label(d,920,858,'95% CI   −0.001 to +0.013',29,'n',MUTED)
    elif shot=='matched':
        label(d,106,164,'ROBUSTNESS CHECK',27,'m',PALE)
        label(d,101,263,'Which aircraft',72,'s')
        label(d,101,347,'was assigned?',72,'s')
        label(d,106,559,'Repeat the analysis on flights',33,'m')
        label(d,106,610,'with a known inbound leg.',33,'m')
        label(d,106,736,'The assignment time is still unknown.',27,'r',MUTED)
        label(d,906,161,'Growth in boosting’s lead',56,'m')
        label(d,910,250,'Two hours out versus one week out  ·  ROC AUC',29,'r',MUTED)
        x0,x1=913,1750
        def x(v):return x0+(x1-x0)*v/.05
        for i,(k,tag) in enumerate([('day','All flights'),('day_matched_inbound','Matched inbound flights')]):
            obj=RESULT[k]['metrics']['auc']['contrasts']['dog:hgb:two-week']
            y=431+i*220
            label(d,x0,y-61,tag,33,'m')
            d.line((x0,y+35,x1,y+35),fill='#364959',width=4)
            end=x(obj['estimate']*eased((t-i*.3)/1.4))
            d.line((x0,y+35,end,y+35),fill=PALE,width=15)
            label(d,x1+36,y-63,f"{obj['estimate']:+.3f}",45,'b',PALE,'ra')
            label(d,x0,y+63,f"95% CI   +{obj['ci_low']:.3f} to +{obj['ci_high']:.3f}",25,'n',MUTED)
        label(d,910,882,'2,180,169 flights had a matched inbound leg.',28,'r',MUTED)
    else:
        raise ValueError(shot)
    return im
