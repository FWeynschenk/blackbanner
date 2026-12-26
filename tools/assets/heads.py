"""Six soldier heads: morph, skin, painted brows/beard/hair, topknot, eyes. Writes work/head<i>.npz + textures."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import mh, tex
from tex import smooth
from PIL import Image
from scipy.spatial import cKDTree
W = os.environ['BB_WORK']; N = 1024
S = mh.sym
SK = mh.SYS + 'skins/'
YA, OA = SK+'young_asian_male/young_lightskinned_male_diffuse3.png', SK+'old_asian_male/old_lightskinned_male_diffuse2.png'
A = 'macrodetails/asian-male-young'; OLD = 'macrodetails/asian-male-old'; M = 'macrodetails/universal-male-young-averagemuscle-averageweight'
HEADS = [
  dict(skin=YA, t={A:1, M:1, 'head/head-oval':.4, **S('cheek/*-cheek-bones-incr',.4)}, brow=5, must=.25, beard=.1, tan=.10),
  dict(skin=YA, t={A:1, M:1, 'head/head-square':.6, 'chin/chin-width-incr':.6, 'nose/nose-scale-horiz-incr':.4, **S('eyes/*-eye-height2-decr',.4)}, brow=9, must=1, beard=0, tan=.2),
  dict(skin=YA, t={A:.9, 'macrodetails/caucasian-male-young':.1, M:1, 'head/head-rectangular':.6, 'nose/nose-scale-vert-incr':.4, **S('cheek/*-cheek-volume-decr',.7), **S('cheek/*-cheek-bones-incr',.7)}, brow=1, must=.9, beard=.8, tan=.16),
  dict(skin=YA, t={A:1, M:1, 'head/head-round':.7, 'head/head-fat-incr':.4, 'mouth/mouth-scale-horiz-incr':.4, 'nose/nose-scale-horiz-incr':.5}, brow=11, must=.8, beard=.35, tan=.24),
  dict(skin=OA, t={A:.45, OLD:.55, M:1, 'head/head-rectangular':.4, **S('cheek/*-cheek-volume-decr',.5), 'chin/chin-prominent-incr':.4}, brow=6, must=1, beard=1, tan=.14, grey=.45),
  dict(skin=YA, t={A:.85, 'macrodetails/caucasian-male-young':.15, M:1, 'head/head-square':.4, 'chin/chin-jaw-drop-incr':.2, 'chin/chin-prominent-incr':.5, 'eyebrows/eyebrows-angle-up':.6, **S('cheek/*-cheek-bones-incr',.8)}, brow=9, must=1, beard=.7, tan=.12),
]
B = mh.base()
def tri(F): return np.array([t for f in F for t in ([f[0],f[1],f[2]], [f[0],f[2],f[3]])[:len(f)-2]])
FB = [(f, ft) for f, ft, g in zip(B[2], B[3], B[4]) if g == 'body']
T0 = B[1]
isl = [(f, ft) for f, ft in FB if min(T0[i][0] for i in ft) > .635 and min(T0[i][1] for i in ft) > .14 and min(T0[i][0] for i in ft) < 1]
F, FT = tri([a for a, _ in isl]), tri([b for _, b in isl])
u0, v0, u1, v1 = .634, .144, .998, .822
WCOL = .78
def uvmap(t): return np.stack([(t[:,0]-u0)/(u1-u0)*WCOL, (t[:,1]-v0)/(v1-v0)], 1)

def build(k, h):
    V0 = mh.curl_hands(mh.human(h['t'])); J = mh.joints(V0); V, Js = mh.scale(V0, J)
    ids, inv = np.unique(np.stack([F.ravel(), FT.ravel()], 1), axis=0, return_inverse=True); inv = inv.ravel()
    P = V[ids[:,0]]; U = uvmap(T0[ids[:,1]]); tris = inv.reshape(-1, 3)
    Wt = mh.weights(len(V))[ids[:,0]]; hd = Js[mh.BI['head']]
    q = lambda b, e='head': mh.scale(np.vstack([V0[:13380], mh.joint(V0, b, e)[None]]))[-1]
    lip = (q('oris05','tail') + q('oris01','tail')) / 2; eyeL, eyeR = q('eye.L'), q('eye.R'); eye = (eyeL + eyeR) / 2; jaw = q('jaw','tail')
    top = P[:,1].max(); zb = P[P[:,1] > eye[1]][:,2].min(); zf = P[P[:,1] > eye[1]][:,2].max(); cz = (zb + zf) / 2
    # hair mask: hairline runs above the forehead, in front of the ears, down to the nape
    def hairline(p):
        x, y, z = p[...,0], p[...,1], p[...,2]; s = (z - zb) / (zf - zb)   # 0 back .. 1 front
        line = np.interp(s, [0,.3,.45,.52,.6,.72,.86,1], [eye[1]-.055, eye[1]-.045, eye[1]-.01, eye[1]-.005, eye[1]+.012, eye[1]+.05, eye[1]+.078, eye[1]+.082])
        return y - line
    bun = np.array([-.018, top + .012, cz - .012])
    hm = smooth(-.004, .014, hairline(P)); ear = (np.abs(P[:,0]) > .066) & (P[:,1] < eye[1] + .012); hm = np.where(ear, 0, hm)
    c = np.array([0, eye[1] + .02, cz]); nrm = P - c; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    P = P + nrm * (hm * .009)[:, None]
    pos, mask = tex.raster(U[tris], P[tris], N)
    pm = tex.pad(pos, mask)
    im = Image.open(h['skin']).convert('RGB'); w = im.size[0]
    im = im.crop((int(u0*w), int((1-v1)*w), int(u1*w), int((1-v0)*w))).resize((int(N*WCOL), N), Image.LANCZOS)
    col = np.zeros((N, N, 3), np.float32); col[:, :int(N*WCOL)] = np.asarray(im, np.float32) / 255; col[:, int(N*WCOL):] = .2
    lum = col.mean(2); detail = lum - tex.nd.gaussian_filter(lum, 6)
    col = tex.linear(col); n1 = tex.fbm3(pm*60, 4, k); n2 = tex.fbm3(pm*14, 3, k+9)
    # sun and wind: tanned, reddened, dusty
    col = col * (1 - h['tan']*np.array([1.2, 2.0, 2.6])) * np.array([.86,.80,.74]); col *= (.86 + .28*n2)[..., None]
    col = col*(1 - .18*smooth(.55,.8,n1)[...,None])
    x, y, z = pm[...,0], pm[...,1], pm[...,2]; ax = np.abs(x); front = smooth(cz+.02, cz+.045, z)
    rng = np.random.default_rng(k); hairc = np.array([.012,.010,.009])*(1-h.get('grey',0)) + np.array([.16,.15,.14])*h.get('grey',0)*.55
    height = detail*3.0; rough = np.full((N, N), .56, np.float32) - .1*smooth(.6,.8,n1)
    strand = lambda a, f, s: tex.noise3(np.stack([a*f, y*55, a*0+s], -1), s)
    def paint(m, ang, f, sc=1, dens=1.0):
        nonlocal col, height, rough
        st = strand(ang, f, 7+k); st2 = strand(ang, f*2.7, 11+k); a = np.clip(m*(.55+.9*st)*dens*1.25 - .12*st2, 0, 1)
        c = hairc*(.55 + 1.6*st2)[..., None]; col = col*(1-a[...,None]) + c*a[...,None]; height = height*(1-a) + (st*.7+st2*.5)*2.2*a*sc; rough = rough*(1-a) + .48*a
    # brows from the fitted MakeHuman brow card (distance to the card)
    bv = mh.fit_clo(V0, mh.SYS + f"eyebrows/eyebrow{h['brow']:03d}/eyebrow{h['brow']:03d}.mhclo")[0]
    bv = mh.scale(np.vstack([V0[:13380], bv]))[13380:]; bc = np.array([[s*np.abs(bv[:,0]).mean(), bv[:,1].mean(), bv[:,2].mean()] for s in (1,-1)])
    xs = np.linspace(.013, .052, 24); arch = eye[1] + .0205 + .004*np.sin((xs-.013)/.039*np.pi*.8) - .10*np.clip(xs-.04,0,1) + (.0015 if k in (1,5) else 0)*(xs-.013)/.03
    d = np.interp(ax, xs, arch); th = np.interp(ax, [.012,.018,.036,.052], [.0016,.0031,.0028,.0006])*(1.25 if h['brow']==9 else 1)
    m = .8*smooth(1.5, .4, np.abs(y-d)/th) * smooth(.010,.016,ax) * smooth(.056,.048,ax) * front
    paint(m, (y-d)*1.2 + ax*.8, 900, 1, 1.0)
    # moustache, goatee, stubble
    ym = lip[1]; r = ax/.030
    if h['must']:
        mc = ym + .0125 - .0075*r**1.6; mt = np.interp(ax, [0,.004,.02,.036,.046],[.0012,.0036,.0040,.0022,.0004])
        paint(smooth(1.2,.5,np.abs(y-mc)/mt)*front*smooth(.046,.038,ax), x*1.0+y*.35*np.sign(x), 700, 1.2, .5+.5*h['must'])
    chin = jaw[1]
    if h['beard']:
        w = .017 + .010*h['beard']; gm = smooth(w, w*.45, ax)*smooth(ym-.012, ym-.020, y)*smooth(cz+.02, cz+.05, z)
        side = smooth(eye[1]-.035, ym-.01, y)*smooth(.030,.044,ax)*smooth(cz-.03,cz,z)*(h['beard']>.6)*.55*smooth(chin-.02,chin+.004,y)
        paint(np.clip(gm*h['beard']+side*h['beard'],0,1), x + .2*z, 520, 1.4, 1)
    st = smooth(ym+.018, ym, y)*smooth(.02,.03,np.hypot(ax, (y-ym)*2.2))*smooth(cz-.01,cz+.02,z)*smooth(chin-.03,chin,y)
    col *= (1 - .22*st*(.6+.8*rng.random((N,N))))[...,None]
    # lids
    for e in (eyeL, eyeR):
        dd = np.hypot((x-e[0])/.0165, (y-e[1])/.0068); col *= (1 - .55*smooth(1.35,.85,dd)*front)[...,None]
    # hair swept up to the topknot: strands radiate around the bun axis
    H = tex.pad(tex.raster(U[tris], np.repeat(hm[tris][...,None],1,2), N)[0], mask)[...,0]
    H = np.clip(H + (tex.noise3(pm*np.array([700,120,700]), 3)-.5)*.7*smooth(0,.5,H)*smooth(1,.5,H), 0, 1)
    az = np.arctan2(x-bun[0], z-bun[2]); lat = np.hypot(x-bun[0], z-bun[2])
    paint(smooth(.18,.85,H), az, 46, 1.8, 1.6)
    col *= (1 - .35*smooth(.0,.35,H)*smooth(.6,.35,H))[...,None]
    # eye and side column textures
    a = np.zeros((N, N), np.float32)
    ex, es = int(N*WCOL)+8, 200
    ei = tex.linear(np.asarray(Image.open(mh.SYS+'eyes/materials/brown_eye.png').convert('RGB').resize((es, es), Image.LANCZOS), np.float32)/255)*.75
    col[8:8+es, ex:ex+es] = ei; height[8:8+es, ex:ex+es] = 0; rough[8:8+es, ex:ex+es] = .12
    gx = np.arange(N-ex)
    bunh = np.tile(gx[None], (330, 1)); yy = np.arange(330)[:, None]
    s1 = tex.noise3(np.stack([bunh*.22 + yy*.10, yy*.012+0*bunh, 0*bunh+1.], -1), 5); col[230:560, ex:] = hairc*(.4+2.0*s1)[...,None]; height[230:560, ex:] = s1*5; rough[230:560, ex:] = .45
    # ribbon + scarf cloth (tinted by the unit colour through alpha)
    yy, xx = np.mgrid[0:N-570, 0:N-ex]; we = (np.sin(xx*1.6)*np.sin(yy*1.6))*.5+.5; fold = tex.fbm3(np.stack([xx*.006, yy*.045, 0*xx+.5], -1), 4, 3)
    col[570:, ex:] = (.42+.35*fold+.12*we)[...,None]; height[570:, ex:] = fold*9+we*.6; rough[570:, ex:] = .92; a[570:, ex:] = 1
    # geometry extras: eyes, bun, ribbon, scarf
    parts = [(P, U, tris, Wt)]
    cu = lambda px, py: np.array([px/N, 1 - py/N])
    ev, et, ef, eft = mh.fit_clo(V0, mh.SYS+'eyes/low-poly/low-poly.mhclo'); ev = mh.scale(np.vstack([V0[:13380], ev]))[13380:]
    EF, EFT = tri(ef), tri(eft); ei_, inv2 = np.unique(np.stack([EF.ravel(), EFT.ravel()],1), axis=0, return_inverse=True)
    EU = np.array(et)[ei_[:,1]]; EU = np.stack([(ex + EU[:,0]*es)/N, 1 - (8 + (1-EU[:,1])*es)/N], 1)
    hw = lambda n, b='head': np.eye(len(mh.BONES))[[mh.BI[b]]*n]
    parts.append((ev[ei_[:,0]], EU, inv2.reshape(-1,3), hw(len(ei_))))
    def grid(fn, nu, nv, rect):
        G = np.array([[fn(i/nu, j/nv) for i in range(nu+1)] for j in range(nv+1)]).reshape(-1,3)
        x0,y0,x1,y1 = rect; UU = np.array([[ (x0+(x1-x0)*i/nu)/N, 1-(y0+(y1-y0)*j/nv)/N] for j in range(nv+1) for i in range(nu+1)])
        t = [q for j in range(nv) for i in range(nu) for q in ((j*(nu+1)+i, j*(nu+1)+i+1, (j+1)*(nu+1)+i+1), (j*(nu+1)+i, (j+1)*(nu+1)+i+1, (j+1)*(nu+1)+i))]
        return G, UU, np.array(t)
    tilt = np.array([-.35, 1, -.12]); tilt /= np.linalg.norm(tilt); e1 = np.cross(tilt, [0,0,1]); e1 /= np.linalg.norm(e1); e2 = np.cross(tilt, e1)
    def bunf(u, v):
        t = v; r = np.interp(t, [0,.12,.3,.55,.8,1], [.020,.021,.030,.031,.021,.001]); r *= 1 + .06*np.sin(u*2*np.pi*3 + t*7); hh = np.interp(t, [0,.12,.3,.55,.8,1], [-.012,.006,.018,.036,.050,.054])
        return bun + tilt*hh + (e1*np.cos(-u*2*np.pi) + e2*np.sin(-u*2*np.pi))*r
    g = grid(bunf, 14, 9, (ex+4, 236, N-4, 552)); parts.append((*g, hw(len(g[0]))))
    def rib(u, v): r = .0235 + .004*np.sin(v*np.pi); return bun + tilt*(-.006+.016*v) + (e1*np.cos(-u*2*np.pi)+e2*np.sin(-u*2*np.pi))*r
    g = grid(rib, 12, 2, (ex+4, 580, N-4, 620)); parts.append((*g, hw(len(g[0]))))
    nk = Js[mh.BI['neck']]
    def scarf(u, v):
        an = -u*2*np.pi; yy = np.interp(v, [0,.25,.5,.75,1], [-.052,-.028,-.004,.014,.008]); r = np.interp(v, [0,.25,.5,.75,1], [.098,.099,.086,.074,.060]); r *= 1 + .05*np.sin(an*3+v*5) + .03*np.sin(an*7-v*9)
        return np.array([np.sin(an)*r*1.0, nk[1] + .025 + yy + .016*(-np.cos(an))*(1-v), nk[2] + .004 + np.cos(an)*r*.92 + .012*(v)])
    g = grid(scarf, 22, 6, (ex+4, 640, N-4, 1000)); w = hw(len(g[0]), 'neck')*.55 + hw(len(g[0]), 'chest')*.45; parts.append((*g, w))
    n0 = 0; VV, UU, TT, WW = [], [], [], []
    for p, u, t, w in parts: VV.append(p); UU.append(u); TT.append(t + n0); WW.append(w); n0 += len(p)
    np.savez(f'{W}/head{k}.npz', V=np.vstack(VV), U=np.vstack(UU), T=np.vstack(TT), W=np.vstack(WW), J=Js, eye=eye, top=top, cz=cz, zb=zb, zf=zf)
    full = mask.copy(); full[:, int(N*WCOL)+2:] = True
    col = tex.pad(col, full); height = tex.pad(height, full)
    nm = tex.normal(tex.nd.gaussian_filter(height, .6), .55, False)*.5+.5
    Image.fromarray(np.dstack([tex.u8(tex.srgb(col)), tex.u8(a)])).save(f'{W}/head{k}_c.png')
    Image.fromarray(np.dstack([tex.u8(nm[...,:2]), tex.u8(rough), tex.u8(0*rough)])).save(f'{W}/head{k}_n.png')   # nx ny rough metal
if __name__ == '__main__':
    for i in ([int(a) for a in sys.argv[1:]] or range(len(HEADS))): build(i, HEADS[i]); print('head', i)
