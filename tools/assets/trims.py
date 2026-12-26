"""Trim sheets: 'gear' (plates, metals, cloth, fur, wood) and 'arms' (shields, banners). Heights become normals."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import mh, tex; from tex import smooth; from PIL import Image, ImageDraw, ImageFont, ImageFilter
W = os.environ['BB_WORK']; PH = mh.DL+'/ph/'; N = 1024
def src(name, k, n, off=0):
    im = Image.open(f'{PH}{name}_{k}.jpg').convert('RGB'); s = min(im.size); off = off % (s//2); im = im.crop((off, off, min(s, off+int(s*.5)), min(s, off+int(s*.5)))).resize((n, n), Image.LANCZOS); return np.asarray(im, np.float32)/255
def noise(n, f, s, o=4, ay=1): y, x = np.mgrid[0:n, 0:n]/n; return tex.fbm3(np.stack([x*f, y*f*ay, 0*x+s*7.3], -1), o, s)
class Sheet:
    def __init__(s): s.c = np.full((N,N,3), .1, np.float32); s.a = np.zeros((N,N), np.float32); s.h = np.zeros((N,N), np.float32); s.r = np.full((N,N), .7, np.float32); s.m = np.zeros((N,N), np.float32)
    def put(s, x, y, c, h, r, m=0, a=0): 
        H, Wd = h.shape; sl = np.s_[y:y+H, x:x+Wd]; s.c[sl] = c; s.h[sl] = h; s.r[sl] = r; s.m[sl] = m; s.a[sl] = a
    def save(s, name, k=.9):
        n = tex.normal(s.h, k, False)*.5+.5
        Image.fromarray(np.dstack([tex.u8(tex.srgb(s.c)), tex.u8(s.a)])).save(f'{W}/{name}_c.png'); Image.fromarray(np.dstack([tex.u8(n[...,:2]), tex.u8(s.r), tex.u8(s.m)])).save(f'{W}/{name}_n.png')
def sdbox(x, y, w, h, r): qx, qy = np.abs(x)-w+r, np.abs(y)-h+r; return np.hypot(np.maximum(qx,0), np.maximum(qy,0)) + np.minimum(np.maximum(qx,qy),0) - r
G = Sheet()
lea = lambda n, o=0: (lambda l: l/l.mean())(tex.linear(src('brown_leather','diff',n,o)).mean(-1))
def plate(n, s, base, metal, rough, cords=True):
    y, x = np.mgrid[0:n, 0:n]; u, v = (x+.5)/n*2-1, (y+.5)/n*2-1; rng = np.random.default_rng(s)
    d = sdbox(u, v, .97, .97, .16); edge = smooth(0, -.12, d); L = lea(n, 40*s); n1, n2 = noise(n, 5, s), noise(n, 16, s+5)
    scr = sum(smooth(.012, .0, np.abs((u-rng.uniform(-1,1))*np.cos(t)+(v-rng.uniform(-1,1))*np.sin(t)))*smooth(.4,.0,np.abs((u-rng.uniform(-.7,.7))*np.sin(t)-(v-rng.uniform(-.7,.7))*np.cos(t))) for t in rng.uniform(0, 3.1, 7))
    h = edge*n*.035 + (1-u*u*.5)*n*.02 + n1*n*.012 - scr*.8 + (L-1)*1.2
    worn = np.clip(smooth(-.16,-.02,d)*(.4+n2) + smooth(.62,.8,n1)*.7 + scr*.6, 0, 1)
    c = np.array(base)[None,None]*(.65+.7*n1)[...,None]*np.clip(L,.5,1.6)[...,None]; c = c*(1-worn[...,None]*.75) + (np.array([.20,.12,.065]) if not metal else np.array(base)*2.0)*worn[...,None]*.75
    r = rough + .28*worn + .15*(n2-.5); a = np.zeros((n,n)); m = np.full((n,n), float(metal))
    dust = smooth(.45,.8,n1)*.35; c = c*(1-dust[...,None]) + np.array([.17,.13,.085])*dust[...,None]; r = r + dust*.4
    if cords:
        for cx, cy, vert in ((-.62,-.55,1),(.62,-.55,1),(0,.52,1)):   # lacing pairs show the cord
            q = sdbox(u-cx, v-cy, .075, .20, .06); w = smooth(.01,-.03,q); tw = .5+.5*np.sin((v-cy)*46+(u-cx)*30); sh = smooth(.12,.0,q)
            c *= (1-.55*sh*(1-w))[...,None]; c = c*(1-w[...,None]) + (.30+.35*tw)[...,None]*w[...,None]; a = np.maximum(a, w); h = h + w*(n*.035+tw*2); r = r*(1-w)+.9*w; m = m*(1-w)
        for cx, cy in ((-.62,.55),(.62,.55),(0,-.6)):
            q = np.hypot(u-cx, v-cy); w = smooth(.10,.075,q); h = h + w*n*.03*np.sqrt(np.clip(1-(q/.11)**2,0,1)); c = c*(1-w[...,None]) + np.array([.36,.23,.10])*w[...,None]; m = np.maximum(m, w*.9); r = r*(1-w)+.42*w
    out = smooth(-.01,.02,d); c = c*(1-.9*out[...,None]); return c, h, np.clip(r,.2,1), m, a
for i in range(4): G.put(256*i, 0, *plate(256, i, (.030,.017,.012), 0, .36))
for i in range(4): G.put(128*i, 256, *plate(128, 10+i, (.23,.17,.11), .85, .40, False))
for i in range(4): G.put(128*i, 384, *plate(128, 20+i, (.16,.085,.045), 0, .55))
q = [plate(128, 30+i, (.030,.017,.012), 0, .36) for i in range(4)]; G.put(512, 256, *[np.concatenate([np.concatenate([q[0][k],q[1][k]],1), np.concatenate([q[2][k],q[3][k]],1)],0) for k in range(5)])
def lset(x, y, n, c, amp, r, name='brown_leather', off=100):
    L = lea(n, off); n1 = noise(n, 4, x+y); G.put(x, y, np.array(c)*(L*(.6+.8*n1))[...,None], (L-1)*amp*3+n1*4, np.clip(r+.25*(n1-.5),.2,1))
lset(768, 256, 256, (.12,.065,.036), 1.5, .55)
def metal(x, y, c1, c2, r):
    n = 256; n1, n2 = noise(n, 6, x+3), noise(n, 3, x+9); f = noise(n, 90, x+2, 2, .04); p = smooth(.52,.72,n1); c = np.array(c1)*(.75+.5*f)[...,None]*(1-p[...,None]*.8) + np.array(c2)*p[...,None]*.8
    G.put(x, y, c, f*1.2+n1*3+p*1.5, np.clip(r+.35*p+.2*(f-.5),.15,1), 1-.75*p)
metal(0, 512, (.60,.43,.21), (.10,.13,.085), .28); metal(256, 512, (.42,.41,.39), (.13,.075,.04), .34)
def cloth(x, y, n, rep, a):
    l = tex.linear(src('rough_linen','diff',n)).mean(-1); l = l/l.mean(); f = noise(n, 4, x+y); G.put(x, y, (.36*l*(.7+.6*f))[...,None]*np.ones(3), l*2.5+f*9, np.full((n,n), .93), 0, a)
cloth(512, 512, 256, 1, 1)
fu = noise(256, 30, 3, 4, .16); fb = noise(256, 5, 8); G.put(768, 512, np.array([.17,.115,.07])*(.25+1.7*fu*(.6+.8*fb))[...,None], fu*16+fb*6, np.full((256,256), .95))
wd = tex.linear(src('weathered_brown_planks','diff',256)); g = noise(256, 40, 12, 3, .05); G.put(0, 768, np.array([.17,.10,.055])*(.45+1.1*g)[...,None]*(.7+.6*noise(256,3,4))[...,None], g*4, .55+.2*g)
def braid(x, y, w, h, a, k=.34):
    yy, xx = np.mgrid[0:h, 0:w]; t = .5+.5*np.sin(xx/w*2*np.pi*4+yy*.35)*np.sin(yy*.35-xx/w*np.pi*4); G.put(x, y, (k*(.4+.9*t))[...,None]*np.ones(3), t*5, np.full((h,w), .9), 0, a)
braid(256, 768, 128, 256, 1)
n = 128; f = noise(256, 9, 21)[:, :128]; l = tex.linear(src('rough_linen','diff',256)).mean(-1)[:, :128]; G.put(384, 768, (np.array([.030,.026,.025])*(l/l.mean()*(.6+.9*f))[...,None]), f*8+l*4, np.full((256,128), .8))   # black lacquered gauze
yy, xx = np.mgrid[0:256, 0:256]; tas = noise(256, 60, 5, 3, .02); G.put(512, 768, (.5*(.3+1.1*tas))[...,None]*np.ones(3), tas*9, np.full((256,256), .85), 0, 1)  # tassel
bone = noise(256, 8, 40); G.put(768, 768, np.array([.55,.47,.34])*(.7+.5*bone)[...,None], bone*4, .5+.2*bone)
hr = noise(256, 60, 9, 3, .015)[:, :128]; G.put(896, 768, np.array([.022,.017,.014])*(.3+1.7*hr)[...,None], hr*13, np.full((256,128), .48))   # horse hair
G.save('gear', .8)
# ---- arms: shields + banners
A = Sheet(); M = 512
def paint_shield(kind, seed):
    n = M; S = 4; im = Image.new('L', (n*2, n*2), 0); d = ImageDraw.Draw(im); y, x = np.mgrid[0:n, 0:n]; u, v = (x+.5)/n*2-1, (y+.5)/n*2-1
    if kind == 0:   # Qin/Chu lacquer: mirrored cloud scrolls
        for sy in (-1, 1):
            for sx in (-1, 1):
                for cx, cy, r0, t0 in ((.45,.34,.24,0),(.38,.74,.18,1.2),(.78,.55,.15,2.2),(.16,.56,.13,.5)):
                    p = [((1+sx*(cx+r0*(1-t/11)*np.cos(t+t0)))*n, (1+sy*(cy+r0*(1-t/11)*np.sin(t+t0)))*n) for t in np.linspace(0, 9.5, 90)]; d.line(p, fill=255, width=17, joint='curve')
        d.line([(n, 0), (n, 2*n)], fill=255, width=22); d.rectangle((26, 26, 2*n-26, 2*n-26), outline=255, width=20)
    else:
        for k in range(-4, 9): d.polygon([(k*256, 0), (k*256+90, 0), (k*256+90+1024, 1024), (k*256+1024, 1024)], fill=255) if k % 2 == 0 else None
        d.rectangle((24, 24, 2*n-24, 2*n-24), outline=255, width=44); d.ellipse((n-190, n-190, n+190, n+190), fill=0, outline=255, width=26)
    p = np.asarray(im.resize((n, n), Image.LANCZOS), np.float32)/255; g = noise(n, 50, seed, 3, .05); n1 = noise(n, 5, seed+4); n2 = noise(n, 22, seed+7); rng = np.random.default_rng(seed)
    cut = np.zeros((n,n))
    for _ in range(26):
        t = rng.uniform(-.5, .5)+rng.choice([0, 1.57]); a, b, L = rng.uniform(-1,1), rng.uniform(-1,1), rng.uniform(.08,.35); s = (u-a)*np.cos(t)+(v-b)*np.sin(t); q = -(u-a)*np.sin(t)+(v-b)*np.cos(t); cut = np.maximum(cut, smooth(.012,.002,np.abs(q))*smooth(L,L*.7,np.abs(s)))
    wear = np.clip(smooth(.58,.75,n1*.6+n2*.4)+cut+smooth(.93,1,np.maximum(np.abs(u),np.abs(v)))*n2*1.6, 0, 1)
    lac = np.array([.028,.012,.010]) if kind == 0 else np.array([.10,.055,.03]); c = lac*(.7+.6*g)[...,None]; c = c*(1-p[...,None]) + .42*(.7+.5*n1)[...,None]*p[...,None]; c = c*(1-wear[...,None]) + (np.array([.21,.13,.075])*(.4+1.1*g)[...,None])*wear[...,None]
    return c, g*2.5+p*1.6-cut*5-wear*1.5, np.clip(.38+.4*wear+.2*(n2-.5),.2,1), 0, p*(1-wear)
A.put(0, 0, *paint_shield(0, 3)); A.put(512, 0, *paint_shield(1, 8))
fonts = {}
for i in (0,1,3,4):
    p = f'{mh.DL}/font/f{i}.ttf'
    from fontTools.ttLib import TTFont
    for c in TTFont(p).getBestCmap(): fonts[chr(c)] = p
def banner(ch, ground, ink, border, x, seed):
    w, h = 256, 512; im = Image.new('L', (w*2, h*2), 0); d = ImageDraw.Draw(im); f = ImageFont.truetype(fonts[ch], 440); b = d.textbbox((0,0), ch, font=f); d.text((w-(b[0]+b[2])/2, h*.80-(b[1]+b[3])/2), ch, fill=255, font=f)
    p = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32)/255; y, xx = np.mgrid[0:h, 0:w]; l = tex.linear(src('rough_linen','diff',512)).mean(-1)[:, :w]; l /= l.mean(); n1 = noise(512, 5, seed)[:, :w]; n2 = noise(512, 30, seed+1)[:, :w]
    p = p*(.75+.25*smooth(.25,.45,n2)); e = np.minimum(np.minimum(xx, w-1-xx), np.minimum(y, h-1-y)); bd = smooth(26, 23, e)*smooth(6, 9, e)
    c = np.array(ground)*np.ones((h,w,1)); c = c*(1-bd[...,None])+np.array(border)*bd[...,None]; c = c*(1-p[...,None])+np.array(ink)*p[...,None]; c = c*(l*(.6+.7*n1))[...,None]; dirt = smooth(.55,.8,n1)*.35; c = c*(1-dirt[...,None])+np.array([.13,.10,.07])*dirt[...,None]
    A.put(x, 512, c, l*2, np.full((h,w), .92))
banner('秦', (.013,.012,.014), (.62,.55,.42), (.33,.03,.02), 0, 1); banner('趙', (.36,.035,.018), (.02,.015,.012), (.05,.03,.02), 256, 2); banner('楚', (.33,.17,.03), (.16,.012,.01), (.22,.02,.015), 512, 3); banner('胡', (.16,.19,.20), (.03,.03,.035), (.42,.36,.26), 768, 4)
A.save('arms', .8)
