from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import imageio_ffmpeg

HERE=Path(__file__).resolve().parent
CACHE=HERE/'shots'
CACHE.mkdir(exist_ok=True)
import editorial
import opening_film
import results_film
import calendar_film

F=imageio_ffmpeg.get_ffmpeg_exe()
FPS=24
ENC=['-c:v','libx264','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-g','48','-video_track_timescale','24000']
FILM=json.loads((HERE/'film.json').read_text())
OPEN={'connection','week','day','hours','network','validation','models','target'}
RESULTS={'ranking','auc','gap','interval','limits','takeaway','model_bars'}
EXTRAS={'matched','baseline'}

def stamp(path):
    return f'{path.name}:{path.stat().st_mtime_ns}'

def run_job(job):
    index,s,last=job
    n=round(last*FPS)-round(s['start']*FPS)
    dur=n/FPS
    shot=s['shot']
    if 'media' in s:
        src=HERE/s['media']
        m=[stamp(src),stamp(HERE/'editorial.py')]
    else:
        mod=opening_film if shot in OPEN else results_film if shot in RESULTS else editorial if shot in EXTRAS else calendar_film
        m=[stamp(Path(mod.__file__)),stamp(HERE.parent/'results/compare_test.json'),stamp(HERE/'daily-delay-rates.json'),stamp(HERE/'network.json'),stamp(HERE/'opening_film.py')]
    dg=hashlib.sha256(json.dumps([s,n,m,stamp(Path(__file__))],sort_keys=True).encode()).hexdigest()[:9]
    out=CACHE/f'{index:02d}-{shot}-{dg}.mp4'
    if out.exists():return out
    part=out.with_suffix('.part.mp4')
    if 'media' in s:
        inp=['-ss',str(s['offset']),'-threads','2','-i',str(src)]
        common=f'fps={FPS},scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080,setsar=1'
        style=s.get('style','plain')
        if style=='weatherpanel':
            common=f'fps={FPS},scale=810:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=810:1080,pad=1920:1080:1110:0:color=0x102335,setsar=1'
        if style!='plain':
            plate=HERE/f'plate-{index}.png'
            editorial.overlay(style).save(plate)
            fadein=.38 if style!='intro' else .63
            delay=3.2 if style=='question' else .40 if style=='intro' else .12
            fg=f'[1:v]format=rgba,fade=t=in:st={delay}:d={fadein}:alpha=1'
            if style not in ('credits','credits_end','weatherpanel'):
                fg+=f',fade=t=out:st={dur-.35}:d=.33:alpha=1'.replace('d=.33','d=0.33')
            fg+='[fg]'
            filtergraph='[0:v]'+common+'[bg];'+fg+';[bg][fg]overlay=0:0:format=yuv420'
            if style in ('credits','credits_end'):
                filtergraph+=f',fade=t=out:st={dur-.33}:d=0.33'
            inp+=['-loop','1','-framerate',str(FPS),'-i',str(plate),'-filter_complex_threads','2','-filter_complex',filtergraph+'[v]','-map','[v]']
        else:
            inp+=['-vf',common,'-map','0:v:0']
        subprocess.run([F,'-hide_banner','-loglevel','error','-y',*inp,'-an','-frames:v',str(n),*ENC,str(part)],check=True)
    else:
        with subprocess.Popen([F,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1920x1080','-framerate',str(FPS),'-i','pipe:0','-vf','scale=out_color_matrix=bt709,setsar=1','-an','-frames:v',str(n),*ENC,str(part)],stdin=subprocess.PIPE) as proc:
            finaldata=None
            for i in range(n):
                t=i/FPS
                if shot=='auc':
                    # Chart progression follows the spoken numbers rather than the author's default reveal.
                    when=s['start']+t
                    if when<130.6:
                        q=0
                    elif when<133.45:
                        q=.5*(when-130.6)/(133.45-130.6)
                    else:q=min(1,.5+.5*(when-133.45)/(135.85-133.45))
                    tt=(1-(1-q)**(1/3))*min(7,max(2,dur*.40))
                    if q==1:tt+=.01
                elif shot=='gap':
                    tt=max(0,(t-1.35)*.32)
                elif shot=='calendar':
                    tt=t
                else:
                    tt=t+s.get('offset_time',0)
                settled=t>8 and shot not in ('auc','gap','day','hours','calendar')
                if finaldata is None or not settled:
                    data=mod.render(shot,tt,dur).tobytes()
                    if settled:finaldata=data
                else:data=finaldata
                proc.stdin.write(data)
            proc.stdin.close()
            if proc.wait(): raise RuntimeError(f'Encode failed for {shot}')
    part.replace(out)
    print(f'{index+1:02d} {shot} {dur:.2f}s',flush=True)
    return out

def all_shots():
    jobs=[(i,s,FILM[i+1]['start'] if i+1<len(FILM) else 240) for i,s in enumerate(FILM)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        parts=list(pool.map(run_job,jobs))
    (HERE/'concat.txt').write_text(''.join(f"file '{p}'\n" for p in parts))
    return parts


if __name__ == '__main__':
    destination = Path(sys.argv[1]).resolve()
    published = HERE / 'ESE4020-Flight-Delay.mp4'
    if destination == published or destination.exists():
        raise SystemExit('Choose a new output file.')
    all_shots()
    subprocess.run([F, '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(HERE/'concat.txt'),
                    '-i', str(published), '-map', '0:v:0', '-map', '1:a:0', '-map', '1:s:0',
                    '-map_chapters', '1', '-map_metadata', '1', '-c', 'copy', '-movflags',
                    '+faststart', str(destination)], check=True)
