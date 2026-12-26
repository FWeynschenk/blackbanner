"""Sound set: CC0 recordings trimmed and levelled, plus synthesised drum, horn, crossbow, body hits and crowd roar."""
import os, sys, glob, subprocess, numpy as np
from scipy import signal as sg
D = os.environ['BB_DL']+'/snd/'; OUT = os.path.join(os.path.dirname(__file__), '../../assets/snd/'); os.makedirs(OUT, exist_ok=True); R = 44100; rng = np.random.default_rng(4)
def rd(p): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',p,'-f','f32le','-ac','1','-ar',str(R),'-'], capture_output=True).stdout, np.float32).copy()
def wr(n, x, peak=.85, br='96k', trim=True):
    x = np.asarray(x, np.float64); 
    if trim: a = np.nonzero(np.abs(x) > np.abs(x).max()*.02)[0]; x = x[max(0,a[0]-60):a[-1]+400]
    x = x/np.abs(x).max()*peak; f = min(300, len(x)//4)
    if trim: x[-f:] *= np.linspace(1,0,f)
    subprocess.run(['ffmpeg','-v','error','-y','-f','f32le','-ar',str(R),'-ac','1','-i','-','-b:a',br,OUT+n+'.mp3'], input=x.astype(np.float32).tobytes(), check=True)
t = lambda s: np.arange(int(R*s))/R
def bp(x, lo, hi, o=2): return sg.sosfilt(sg.butter(o, [lo, hi], 'band', fs=R, output='sos'), x)
def lp(x, f): return sg.sosfilt(sg.butter(2, f, 'low', fs=R, output='sos'), x)
noise = lambda s: rng.standard_normal(int(R*s))
def verb(x, s=1.6, mix=.35): ir = noise(s)*np.exp(-t(s)*4/s); ir = lp(ir, 3500); y = sg.fftconvolve(np.r_[x, np.zeros(len(ir))], ir)[:len(x)+len(ir)]; y = y/np.abs(y).max(); z = np.r_[x, np.zeros(len(ir))]; return z/np.abs(z).max()*(1-mix)+y*mix
cl = sorted(glob.glob(D+'20-sword*/sword_clash*/*.ogg'))
for i, f in enumerate(cl[:7]): x = rd(f); wr(f'clash{i}', sg.sosfilt(sg.butter(1, 7000, 'low', fs=R, output='sos'), x))
for i, f in enumerate(sorted(glob.glob(D+'swishes*/swishes/swishes/*.wav'))[:5]): wr(f'swish{i}', rd(f), .6)
for i, f in enumerate(sorted(glob.glob(D+'footsteps*/footsteps/footsteps/step_lth*.ogg'))[:4]): wr(f'step{i}', rd(f), .5)
for i in range(4):   # weapon into a body: wet thud + cloth/leather crack
    q = t(.32); x = np.sin(2*np.pi*(95-90*q)*q)*np.exp(-q*22)+.7*bp(noise(.32), 300, 1500+400*i)*np.exp(-q*(38+6*i))+.35*bp(noise(.32), 2200, 5200)*np.exp(-q*85); wr(f'hit{i}', np.tanh(x*2))
for i in range(3):   # wood/shield block
    q = t(.3); x = sum(a*np.sin(2*np.pi*f*(1+.03*i)*q)*np.exp(-q*d) for f, a, d in ((165,1,20),(312,.6,30),(540,.35,44),(870,.2,60)))+.6*bp(noise(.3), 400, 2600)*np.exp(-q*60); wr(f'block{i}', np.tanh(x*1.6))
q = t(.5); wr('shot', np.tanh(2*(np.sin(2*np.pi*(140-60*q)*q)*np.exp(-q*20)+bp(noise(.5), 500, 3000)*np.exp(-q*50)+.3*np.sin(2*np.pi*230*q+3*np.sin(2*np.pi*37*q))*np.exp(-q*9))))
q = t(.35); wr('whiz', bp(noise(.35), 1800, 4200)*np.exp(-((q-.15)/.07)**2)); q = t(.22); wr('thunk', np.sin(2*np.pi*190*q)*np.exp(-q*40)+.5*bp(noise(.22), 700, 3500)*np.exp(-q*90))
gr = sorted(glob.glob(D+'5-hit*/5Hit_Sounds/ogg/hit*.ogg')); ye = [f for f in sorted(glob.glob(D+'male*/z/**/*.*', recursive=True)) if f.lower().endswith(('.wav','.ogg','.mp3','.flac')) and 'MACOSX' not in f]
for i, f in enumerate(gr[:5]): wr(f'grunt{i}', rd(f), .7)
wr('die0', rd(D+'5-hit-sounds-dying/5Hit_Sounds/ogg/die1.ogg'), .7); Y = [rd(f) for f in ye]; Y = [y for y in Y if len(y) > R*.2]; print(len(ye), [round(len(y)/R,2) for y in Y])
for i, y in enumerate(sorted(Y, key=len)[-6:]): wr(f'yell{i}', y[:int(R*1.8)], .75)
def crowd(sec, n, src, lo=.72, hi=1.12, env=None):
    out = np.zeros(int(R*sec)+R*9)
    for _ in range(n):
        y = src[rng.integers(len(src))]; r = rng.uniform(lo, hi); y = np.interp(np.arange(0, len(y)-1, r), np.arange(len(y)), y); y = y/np.abs(y).max(); y = lp(y, rng.uniform(900, 3800)); a = int((rng.random() if env is None else env(rng.random()))*R*sec); out[a:a+len(y)] += y*rng.uniform(.2,1)
    return out
src = [y for y in Y if len(y) > R*.35] or Y
x = verb(crowd(1.6, 90, src, env=lambda u: u*.5), 1.8, .5)[:int(R*4.2)]; x[-R:] *= np.linspace(1,0,R); wr('charge', x, .85)
def loopy(x, sec, f=1.0): n, k = int(R*sec), int(R*f); y = x[k:k+n].copy(); w = np.linspace(0,1,k); y[-k:] = y[-k:]*(1-w)**.5+x[:k]*w**.5; return y
L = 9; m = crowd(L+2, 150, src+[rd(f) for f in gr[:5]], .65, 1.05)
for _ in range(75): y = rd(cl[rng.integers(len(cl))]); y = lp(y/np.abs(y).max(), 5200)*rng.uniform(.05,.45); a = int(rng.random()*R*(L+1)); m[a:a+len(y)] += y
m = verb(m, 1.4, .55); wr('battle', loopy(m[R//2:], L), .7, '96k', False)
wd = rd(D+'windy-ambient-noise/windy_ambiance.ogg'); print('wind', len(wd)/R); wr('wind', loopy(lp(wd, 2500), min(12, len(wd)/R-1.5)), .55, '64k', False)
tr = rd(D+'horse-trotting/Trot.ogg'); print('trot', len(tr)/R); e = np.convolve(np.abs(tr), np.ones(600)/600, 'same'); p, _ = sg.find_peaks(e, height=e.max()*.35, distance=int(R*.09)); print('hoof peaks', np.round(p/R,2)[:20])
for i, a in enumerate(p[1:5]): s = tr[max(0,a-900):a+4200]; wr(f'hoof{i}', lp(s, 4200)+.6*np.sin(2*np.pi*70*t(len(s)/R)[:len(s)])*np.exp(-t(len(s)/R)[:len(s)]*30)*np.abs(s).max(), .8)
def drum(f=62, d=5): q = t(1.6); return np.tanh(2.2*(np.sin(2*np.pi*(f*q+18*(1-np.exp(-q*28))/28*2))*np.exp(-q*d)+.5*np.sin(2*np.pi*f*1.59*q)*np.exp(-q*9)+.35*bp(noise(1.6), 120, 900)*np.exp(-q*34)))
wr('drum', verb(drum(), 2.2, .28), .95, '96k')
q = t(2.6); f0 = 146*(1+.02*np.sin(2*np.pi*5*q)*np.clip(q-1,0,1))*np.interp(q, [0,.12,2.3,2.6], [.90,1,1,.95]); ph = 2*np.pi*np.cumsum(f0)/R; env = np.interp(q, [0,.10,.5,2.1,2.6], [0,.8,1,.9,0]); h = sum(np.sin(k*ph+k*.3)*np.interp(k, [1,3,6,14], [1,.8,.45,.04]) for k in range(1,15)); wr('horn', verb(lp(np.tanh(h*.8)*env+bp(noise(2.6), 300, 1200)*.03*env, 2600), 2.6, .4), .8, '96k')
q = t(.7); ny = sum(np.sin(2*np.pi*k*np.cumsum(np.interp(q, [0,.12,.7], [520,820,420])*(1+.035*np.sin(2*np.pi*13*q)))/R)/k for k in range(1,9)); x = np.r_[ny*np.interp(q, [0,.06,.4,.7], [0,1,.6,0]), np.zeros(R//4)]; wr('neigh', verb(bp(np.tanh(x*1.5)+.25*np.r_[noise(.7), np.zeros(R//4)][:len(x)]*np.abs(x), 380, 3400), .9, .3), .55)
q = t(1.1); c = rd(sorted(glob.glob(D+'fantasy*/weapons-apparel/sfx/seax-unsheathe-02.wav'))[0]); wr('draw', c, .6)
