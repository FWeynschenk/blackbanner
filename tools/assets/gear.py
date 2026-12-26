"""Armour, headgear, shields and weapons as rigidly weighted plates. Each part: <name>_l{0,1,2}.npz."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import mh; from tex import smooth; from scipy.spatial import cKDTree
W = os.environ['BB_WORK']; N = 1024; BI = mh.BI; NB = len(mh.BONES)
bd = np.load(W+'/body.npz'); J = bd['J']; BV, BW = bd['V'], bd['W']; hd = np.load(W+'/head0.npz')
LAC = [(256*i, 0, 256*i+256, 256) for i in range(4)]; SCA = [(128*i, 256, 128*i+128, 384) for i in range(4)]; LEA = [(128*i, 384, 128*i+128, 512) for i in range(4)]
LAC4 = (512,256,768,512); HIDE = (768,256,1024,512); BRZ = (0,512,256,768); IRN = (256,512,512,768); CLO = (512,512,768,768); FUR = (768,512,1024,768); WOOD = (0,768,256,1024); CORD = (256,768,384,1024); GAUZE = (384,768,512,1024); TAS = (512,768,768,1024); BONE = (768,768,896,1024); HAIR = (896,768,1024,1024)
SHA = (0,0,512,512); SHB = (512,0,1024,512)
one = lambda b: np.eye(NB)[BI[b]]
class G:
    def __init__(s): s.V=[]; s.U=[]; s.T=[]; s.W=[]; s.n=0
    def add(s, V, U, T, w):
        V = np.asarray(V, float); s.V.append(V); s.U.append(np.asarray(U, float)); s.T.append(np.asarray(T, int)+s.n); s.W.append(np.broadcast_to(w, (len(V), NB)) if np.ndim(w)==1 else w); s.n += len(V)
    def grid(s, fn, nu, nv, rect, w, flip=False, wrap=None):
        P = np.array([fn(i/nu, j/nv) for j in range(nv+1) for i in range(nu+1)]); x0,y0,x1,y1 = rect; e = 1.5
        U = np.array([[(x0+e+(x1-x0-2*e)*i/nu)/N, 1-(y0+e+(y1-y0-2*e)*j/nv)/N] for j in range(nv+1) for i in range(nu+1)]); T = []
        for j in range(nv):
            for i in range(nu):
                a,b,c,d = j*(nu+1)+i, j*(nu+1)+i+1, (j+1)*(nu+1)+i+1, (j+1)*(nu+1)+i; T += [(a,d,c),(a,c,b)] if not flip else [(a,c,d),(a,b,c)]
        s.add(P, U, T, w)
    def tube(s, pts, rad, k, rect, w, cap=True, squash=None):
        pts = np.asarray(pts, float); R = []
        for i, p in enumerate(pts):
            t = pts[min(i+1,len(pts)-1)]-pts[max(i-1,0)]; t /= np.linalg.norm(t)+1e-9; a = np.cross(t, [0,0,1.] if abs(t[2])<.9 else [1.,0,0]); a /= np.linalg.norm(a); b = np.cross(t, a); q = squash or (1,1)
            R.append([p+(a*np.cos(x)*q[0]+b*np.sin(x)*q[1])*rad[i] for x in np.linspace(0,2*np.pi,k+1)])
        if cap: R = [[pts[0]]*(k+1)]+R+[[pts[-1]]*(k+1)]
        n = len(R)-1; s.grid(lambda u,v: R[int(round(v*n))][int(round(u*k))], k, n, rect, w, True)
    def solid(s, outline, th, rect, w, scale=6.0, bevel=.5):
        """Blade: closed 2D outline (x,y) with centre ridge thickness th along z."""
        o = np.asarray(outline, float); c = o.mean(0); n = len(o); x0,y0,x1,y1 = rect
        inn = c+(o-c)*bevel; uv = lambda p: np.stack([(x0+8+((p[:,0]*scale)%1*.9+.02)*(x1-x0-16))/N, 1-(y0+8+((p[:,1]*scale*.25)%1*.9+.02)*(y1-y0-16))/N],1)
        for z in (1,-1):
            V = np.vstack([np.c_[o, np.zeros(n)], np.c_[inn, np.full(n, th*z)], [[*c, th*z]]]); q = np.vstack([o, inn, c[None]]); lo = q.min(0); sp = (q.max(0)-lo).max()+1e-6; U = np.stack([(x0+10+(q[:,0]-lo[0])/sp*(x1-x0-20))/N, 1-(y0+10+(q[:,1]-lo[1])/sp*(y1-y0-20))/N],1)
            T = [t for i in range(n) for t in ((i,(i+1)%n,n+(i+1)%n),(i,n+(i+1)%n,n+i),(n+i,n+(i+1)%n,2*n))]
            s.add(V, U, T if (z>0) == (area(o)>0) else [t[::-1] for t in T], w)
    def strip(s, L, Rr, rect, w, two=True):
        """Double-edged blade from left/right edge polylines with a raised spine. L,Rr: (k,3), returns both faces."""
    def save(s, name, tex='gear'): np.savez(f'{W}/{name}.npz', V=np.vstack(s.V), U=np.vstack(s.U), T=np.vstack(s.T), W=np.vstack(s.W), J=J, tex=tex); return s.n, sum(map(len, s.T))
def area(o): x,y = o[:,0],o[:,1]; return .5*np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y)
rng = np.random.default_rng(5)
# ---- torso surface: support radius of the clothed body
tv = BV[(np.abs(BV[:,0]) < .205) & (BV[:,1] > .78) & (BV[:,1] < 1.38) & (bd['part'] == 0)]
ang = np.linspace(0, 2*np.pi, 73); YS = np.linspace(.80, 1.36, 15); D = np.stack([np.sin(ang), np.cos(ang)], 1); CZ = -.018
RR = []
for y in YS: p = tv[(np.abs(tv[:,1]-y) < .035)][:,[0,2]]-[0,CZ]; RR.append((p@D.T).max(0))
RR = np.array(RR); RR = (np.roll(RR[:,:-1],1,1)+RR[:,:-1]*2+np.roll(RR[:,:-1],-1,1))/4; RR = np.c_[RR, RR[:,:1]]
def torso(a, y, off=.012):
    a = a % (2*np.pi); fy = np.clip((y-YS[0])/(YS[1]-YS[0]), 0, len(YS)-1.001); j = int(fy); t = fy-j; r = (1-t)*np.interp(a, ang, RR[j])+t*np.interp(a, ang, RR[j+1])
    r = r*(1-.20*smooth(1.27,1.40,y)*abs(np.cos(a)))+off; return np.array([np.sin(a)*r, y, CZ+np.cos(a)*r])
btree = cKDTree(BV[bd['part']==0]); BW0 = BW[bd['part']==0]
def near(p, arms=False):
    _, i = btree.query(p, k=12); w = BW0[i].mean(0).copy()
    if not arms:
        for b in ('uarmL','uarmR','farmL','farmR','clavL','clavR'): w[BI['chest']] += w[BI[b]]*1.0; w[BI[b]] = 0
    for b in ('thighL','thighR','skirtF','skirtB'): w[BI['pelvis']] += w[BI[b]]*.6; w[BI['skirtF' if p[2] > CZ else 'skirtB']] += w[BI[b]]*.4 if b.startswith('thigh') else 0; w[BI[b]] = 0 if b.startswith('thigh') else w[BI[b]]*.4
    return w/w.sum()
def plate(g, S, c, half, rects, w, lod, tilt=.006, th=.0045):
    """Bent plate patch on surface S(u,v) about c with a skirted edge."""
    rect = rects[rng.integers(len(rects))]; j = rng.normal(0, .02, 2)
    def f(u, v, d=0):
        p = S(c[0]+(u-.5)*2*half[0]*(1+j[0]*(v-.5)), c[1]-(v-.5)*2*half[1]); n = p-S.axis(p); n /= np.linalg.norm(n); return p+n*(tilt*v+.002*(1-(2*u-1)**2)*0+d)
    if lod == 0:
        g.grid(lambda u, v: f(u, v, th), 2, 1, rect, w); x0,y0,x1,y1 = rect; e = (x0+2, y1-14, x1-2, y1-4)
        g.grid(lambda u, v: f(u, 1, th*(1-v)), 2, 1, e, w); g.grid(lambda u, v: f(0, u, th*v), 1, 1, e, w); g.grid(lambda u, v: f(1, u, th*(1-v)), 1, 1, e, w)
    else: g.grid(lambda u, v: f(u, v, th*.6), 1, 1, rect, w)
class Tor:
    def __init__(s, off=.012): s.off = off
    def __call__(s, a, y): return torso(a, y, s.off)
    def axis(s, p): return np.array([0, p[1], CZ])
def arm(side, off, top=.0):
    UA, FA = J[BI['uarm'+side]], J[BI['farm'+side]]; t = (FA-UA)/np.linalg.norm(FA-UA); sx = 1 if side=='L' else -1; o = np.array([sx*.55, 1, 0]); o -= t*(o@t); o /= np.linalg.norm(o); f = np.array([0,0,1.])
    class A:
        def __call__(s, a, y):   # a: angle around the arm (0 = outside/top), y: distance down the arm from the shoulder (negative going down)
            d = -y; r = np.interp(d, [-.04,0,.05,.13,.24], [.070,.098,.112,.110,.106])+off; return UA+t*(d-.012)+(o*np.cos(a)+f*np.sin(a))*r
        def axis(s, p): return UA+t*((p-UA)@t)
    return A()
def cuirass(g, rows, col, plates, lod, front_low, back_low, top, arms_rows=4, arm_cols=5, off=.012, arm_off=.0, pteruge=False):
    S = Tor(off); hh = (top-front_low)/rows/2
    for r in range(rows):
        y = top-hh*(2*r+1); n = max(8, int(round(2*np.pi*.165/col)))
        for i in range(n):
            a = 2*np.pi*(i+(.5 if n%2==0 else 0))/n; p = S(a, y); fr = np.cos(a)
            if y > 1.19 and abs(p[0]) > .150: continue
            if y > 1.31 and abs(p[0]) > .135: continue
            if y > 1.325 and abs(p[0]) < .05 and fr > 0: continue
            low = front_low+.075*(1-abs(np.cos(a)))**.8 if fr > 0 else back_low+.02
            if y-hh*.4 < low: continue
            plate(g, S, (a, y), (np.pi/n*1.10, hh*1.22), plates, near(p), lod, tilt=.007+.0008*(r%2), th=.005)
    for sx in (1,-1):   # shoulder straps
        def strap(u, v):
            z = np.interp(v, [0,.2,.5,.8,1], [.115,.085,-.01,-.095,-.12]); y = np.interp(v, [0,.2,.5,.8,1], [1.30,1.372,1.402,1.368,1.29]); return np.array([sx*(.082+.05*u), y-.016*u, z+CZ+.012])
        g.grid(strap, 1, 5 if lod < 2 else 3, HIDE if plates is LEA else CORD, one('chest')*.8+one('clav'+('L' if sx>0 else 'R'))*.2, flip=sx<0)
    if arms_rows:
        for side in 'LR':
            A = arm(side, arm_off); hh2 = .030
            for r in range(arms_rows):
                for i in range(arm_cols):
                    a = (i-(arm_cols-1)/2)*.56; y = .012-hh2*2*r
                    plate(g, A, (a if side=='L' else a, y), (.31, hh2*1.25), plates, one('uarm'+side)*.75+one('clav'+side)*.25 if r==0 else one('uarm'+side), lod, tilt=.006+.004*r*0)
            if lod < 2: g.grid(lambda u, v: A((u-.5)*2.9, .055-.03*v)+np.array([0,.004,0]), 6, 1, CORD, one('uarm'+side)*.5+one('clav'+side)*.5, flip=False)
def fixwind(g):   # make every triangle face away from the body axis of its bone cluster
    pass
def bow_ribbon(g, p, w, s=1.0):
    for q, L in ((-1,.035),(1,.035)): g.grid(lambda u, v: p+np.array([q*u*L*s, (v-.5)*.022*s*(.4+u)+.006*s, .008+.010*np.sin(u*np.pi)]), 3, 1, CLO, w, flip=q>0); g.grid(lambda u, v: p+np.array([q*(.004+.012*v)*s+(u-.5)*.014, -v*.075*s, .006+.004*np.sin(v*5)]), 1, 3, CLO, w)
out = {}
for lod in (0,1,2):
    k = 1 if lod < 2 else 1.75
    g = G(); cuirass(g, round(8/k), .058*k, LAC if lod<2 else [LAC4], lod, .845, .92, 1.335, 4 if lod<2 else 2, 5 if lod<2 else 3); out[f'arm_qin_l{lod}'] = g.save(f'arm_qin_l{lod}')
    g = G(); cuirass(g, round(5/k), .098*k, LEA, lod, .90, .93, 1.335, 3 if lod<2 else 2, 4 if lod<2 else 3, off=.010); out[f'arm_zhao_l{lod}'] = g.save(f'arm_zhao_l{lod}')
    k = 1 if lod < 1 else 1.4 if lod < 2 else 2.2
    g = G(); cuirass(g, round(13/k), .036*k, SCA, lod, .80, .90, 1.335, 5 if lod<1 else 4 if lod<2 else 2, 6 if lod<1 else 5 if lod<2 else 3)
    w = one('chest')
    if lod < 2:
        for x in (-.075,.075): bow_ribbon(g, torso(np.arctan2(x,.13), 1.285, .030), w)
        bow_ribbon(g, torso(0, 1.24, .032), w, 1.3); bow_ribbon(g, torso(np.pi, 1.27, .030)+[0,0,-.01], w, 1.2)
    out[f'arm_scale_l{lod}'] = g.save(f'arm_scale_l{lod}')
    # steppe fur vest
    g = G(); nu = (22,14,9)[lod]
    def vest(u, v): a = u*2*np.pi; y = np.interp(v, [0,1], [1.335,.86]); p = torso(a, y, .022+.012*np.sin(v*9+u*20)*.5); return p
    for lo, hi in ((.05,.215),(.285,.715),(.785,.95)):   # front halves and back, open at the armholes above
        g.grid(lambda u, v: vest(lo+(hi-lo)*u, .0+.32*v), max(3,int(nu*(hi-lo))), 2, FUR, one('chest'))
    P = lambda u, v: vest(u, .32+.68*v); n0 = g.n; g.grid(P, nu, 5 if lod<2 else 3, FUR, one('chest')); V = g.V[-1]; g.W[-1] = np.array([near(p) for p in V])
    g.grid(lambda u, v: np.array([np.sin(u*2*np.pi)*(.10-.03*v), 1.335+.055*v+.012*np.sin(v*3.1), .0+np.cos(u*2*np.pi)*(.10-.03*v)])*1.0+[0,0,-.005], 14 if lod<2 else 8, 3, FUR, one('chest')*.6+one('neck')*.4)
    for sx in (1,-1): g.grid(lambda u, v: np.array([sx*(.06+.11*u), np.interp(v,[0,.5,1],[1.33,1.405-.03*u,1.33]), np.interp(v,[0,.5,1],[.13,0,-.14])+CZ]), 2, 4, FUR, one('chest')*.7+one('clav'+('L' if sx>0 else 'R'))*.3, flip=sx<0)
    out[f'arm_fur_l{lod}'] = g.save(f'arm_fur_l{lod}')
# ---- headgear on the head bone
top, cz, zb, zf, eye = (hd[k] for k in ('top','cz','zb','zf','eye')); H = one('head'); hy = eye[1]
def dome(a, v, off, low): # v 0 crown .. 1 rim
    ph = v*np.pi/2*1.02; rz, rx = (zf-zb)/2+off, .079+off; yb = hy+low; hgt = top-yb+off; return np.array([np.sin(a)*np.sin(ph)*rx, yb+np.cos(ph)*hgt, cz+np.cos(a)*np.sin(ph)*rz])
for lod in (0,1,2):
    s = (1,.7,.45)[lod]; n = lambda k: max(3, int(round(k*s)))
    # lamellar helmet: ringed plates, crown disc, cheek and neck flaps
    g = G()
    for r in range(4 if lod<2 else 2):
        rows = 4 if lod<2 else 2; m = (9,13,16,17)[r] if lod==0 else (7,10,12,12)[r] if lod==1 else (6,8)[r]; v0, v1 = .16+.84*r/rows, .16+.84*(r+1.18)/rows
        for i in range(m):
            a = 2*np.pi*(i+.5*(r%2))/m; q = np.pi/m*1.1; g.grid(lambda u, v: dome(a+(u-.5)*2*q, min(1.0, v0+(v1-v0)*v), .026+.005*v-.001*(i%2), .028), 1 if lod else 2, 1, LAC[(i+r)%4], H)
    g.grid(lambda u, v: dome(u*2*np.pi, .22*v, .036-.004*v, .028), n(12), 2, IRN, H)
    for r in range(3 if lod<2 else 1):
        m = (13,9,6)[lod]
        for i in range(m):
            a = np.interp(i/(m-1), [0,1], [1.15, 2*np.pi-1.15]); y0 = hy+.028-.045*r
            def fl(u, v): aa = a+(u-.5)*2*(2*np.pi-2.3)/(m-1)*.56; R = .112+.011*r+.006*v; return np.array([np.sin(aa)*(R-.012), y0-(.054 if lod<2 else .14)*v, cz+np.cos(aa)*(R+.004)])
            g.grid(fl, 1, 1, LAC[i%4], H)
    out[f'hat_lam_l{lod}'] = g.save(f'hat_lam_l{lod}')
    # bronze helmet with crest knob and tassel
    g = G(); g.grid(lambda u, v: dome(u*2*np.pi, v, .024+.003*(v>.86), .022), n(20), n(8), BRZ, H)
    g.grid(lambda u, v: np.array([np.sin(np.interp(u,[0,1],[1.2,2*np.pi-1.2]))*(.100+.004*v), hy+.022-.115*v, cz+np.cos(np.interp(u,[0,1],[1.2,2*np.pi-1.2]))*(.118+.006*v)]), n(14), n(3), BRZ, H)
    g.tube([[0,top+.02,cz],[0,top+.045,cz],[0,top+.052,cz]], [.010,.007,.012], n(8), BRZ, H); g.grid(lambda u, v: np.array([np.sin(u*6.283)*(.008+.035*v**.6), top+.056-.075*v**1.6+.02*np.sin(v*3.1), cz-.01*v+np.cos(u*6.283)*(.008+.035*v**.6)]), n(10), n(4), TAS, H)
    out[f'hat_brz_l{lod}'] = g.save(f'hat_brz_l{lod}')
    # soft cap over the topknot
    g = G(); bx = -.018
    def cap(u, v): a = u*2*np.pi; p = dome(a, v, .013+.0025*np.sin(a*5+v*8), .035); k = smooth(.55,.0,v); q = np.array([bx+np.sin(a)*(.042*v/.55), top+.062-.03*(v/.55)**2, cz-.012+np.cos(a)*(.042*v/.55)]) if v < .55 else p; return p*(1-k)+q*k
    g.grid(cap, n(18), n(9), CLO, H); g.grid(lambda u, v: dome(u*2*np.pi, 1, .017, .046-.016*v), n(18), 1, CORD, H); out[f'hat_cap_l{lod}'] = g.save(f'hat_cap_l{lod}')
    # officer's heguan: lacquered board swept back with twin tails
    g = G()
    for sx in (1,-1):
        g.grid(lambda u, v: np.array([sx*(.004+.030*u), top+.012+np.interp(v,[0,.35,.7,1],[-.008,.030,.058,.030])+.006*u, cz+np.interp(v,[0,.35,.7,1],[.062,.020,-.075,-.135])]), 2, n(9), GAUZE, H, flip=sx>0); g.grid(lambda u, v: np.array([sx*(.034), top+.018+np.interp(v,[0,.35,.7,1],[-.008,.030,.058,.030])-.026*u, cz+np.interp(v,[0,.35,.7,1],[.062,.020,-.075,-.135])]), 1, n(9), GAUZE, H, flip=sx>0)
        g.tube([[sx*.012,top+.040,cz-.13],[sx*.03,top+.075,cz-.17],[sx*.055,top+.07,cz-.215]], [.007,.005,.002], n(6), TAS, H)
        g.tube([[sx*.050,top-.014,cz+.03],[sx*.079,hy+.01,cz+.028],[sx*.062,hy-.075,cz+.045],[sx*.010,hy-.118,cz+.058]], [.0028]*4, 4, CORD, H)
    g.grid(lambda u, v: dome(u*2*np.pi, .60, .011, .030)*[1,0,1]+[0,top-.030+.022*v+.010*(1-v)*0,0], n(18), 1, BRZ, H); out[f'hat_guan_l{lod}'] = g.save(f'hat_guan_l{lod}')
    g = G(); g.grid(lambda u, v: dome(u*2*np.pi, v*.86, .016, .03)+[0,.022*smooth(.5,0,v),0], n(16), n(6), HIDE, H)
    g.grid(lambda u, v: dome(u*2*np.pi, 1, .012+.022*np.sin(v*np.pi), .076-.052*v), n(18), n(4), FUR, H)
    for sx in (1,-1): g.grid(lambda u, v: np.array([sx*(.092-.012*v), hy+.035-.105*v, cz+.028-.062*u]), 1, n(3), FUR, H, flip=sx>0)
    out[f'hat_fur_l{lod}'] = g.save(f'hat_fur_l{lod}')
# ---- weapons: local frame = weapon bone. +Y toward the tip, edge along +/-X, grip at the origin
def weapon(name, fn, bone='weapon', tex='gear'):
    for lod in (0,1,2):
        g = G(); fn(g, lod); 
        for i in range(len(g.V)): g.V[i] = g.V[i]+J[BI[bone]]; g.W[i] = np.broadcast_to(one(bone), (len(g.V[i]), NB))
        out[f'{name}_l{lod}'] = g.save(f'{name}_l{lod}', tex)
Z = one('weapon')
def blade(g, y0, y1, w0, w1, th, lod, rect=BRZ, tip=.10, waist=0):
    ys = [y0, y0+(y1-y0)*.45, y0+(y1-y0)*.7, y1-tip, y1]; ws = [w0, w0*(1-waist), w1, w1*.92, 0]; ts = [th, th, th*.85, th*.7, 0]
    if lod == 2: ys, ws, ts = [ys[i] for i in (0,3,4)], [ws[i] for i in (0,3,4)], [ts[i] for i in (0,3,4)]
    k = len(ys)-1
    for z in (1,-1): g.grid(lambda u, v: np.array([(u-.5)*2*ws[int(round(v*k))]*z, ys[int(round(v*k))], z*ts[int(round(v*k))]*(1-abs(2*u-1))]), 2, k, rect, Z, flip=False)
def jian(g, lod, L=.72, y0=.075):
    blade(g, y0, y0+L, .0195, .0165, .0052, lod, BRZ, .09, .06); g.solid([(-.036,y0-.012),(.036,y0-.012),(.030,y0+.012),(.0,y0+.022),(-.030,y0+.012)], .012, BRZ, Z, bevel=.7)
    g.tube([[0,-.075,0],[0,-.03,0],[0,.02,0],[0,y0-.01,0]], [.0125,.0145,.0140,.0125], (8,6,4)[lod], CORD, Z); g.tube([[0,-.092,0],[0,-.084,0],[0,-.075,0]], [.020,.024,.014], (10,8,5)[lod], BRZ, Z)
def shaft(g, a, b, r, lod, red=True):
    n = (8,6,4)[lod]; g.tube([[0,a,0],[0,(a+b)/2,0],[0,b,0]], [r*1.05,r,r*.95], n, WOOD, Z)
    g.tube([[0,a-.05,0],[0,a,0],[0,a+.05,0]], [r*.6,r*1.25,r*1.2], n, BRZ, Z)
    if lod < 2:
        for y in (-.16,.16): g.tube([[0,y-.08,0],[0,y+.08,0]], [r*1.12]*2, n, CORD, Z, cap=False)
def tassel(g, y, lod, L=.11): g.grid(lambda u, v: np.array([np.sin(u*6.283)*(.017+.022*v**.7), y-L*v, np.cos(u*6.283)*(.017+.022*v**.7)]), (10,7,4)[lod], 2 if lod<2 else 1, TAS, Z)
def ge(g, y, lod, s=1.0):   # dagger-axe blade, sweeping hook edge toward +X
    g.solid(np.array([(.018,y-.035),(.05,y-.012),(.12,y+.012),(.205,y+.030),(.255,y+.052),(.205,y+.062),(.11,y+.056),(.018,y+.060)])*[s,1], .0055, BRZ, Z, bevel=.62); g.solid(np.array([(.030,y-.17),(.018,y-.17),(.018,y+.0),(.05,y-.012),(.038,y-.07)])*[1,1], .004, BRZ, Z, bevel=.6)
    g.solid([(-.018,y+.004),(-.018,y+.044),(-.095,y+.050),(-.085,y+.026),(-.095,y+.004)], .004, BRZ, Z, bevel=.7)
SH = .0145
def ji(g, lod): shaft(g, -.95, 1.42, SH, lod); ge(g, 1.33, lod); blade(g, 1.42, 1.70, .021, .017, .008, lod, BRZ, .08); g.tube([[0,1.28,0],[0,1.44,0]], [.019,.017], (8,6,4)[lod], BRZ, Z); tassel(g, 1.26, lod)
def geaxe(g, lod): shaft(g, -.80, 1.02, SH, lod); ge(g, .93, lod, 1.08); g.tube([[0,.88,0],[0,1.03,0],[0,1.05,0]], [.019,.018,.006], (8,6,4)[lod], BRZ, Z)
def spear(g, lod): shaft(g, -.95, 1.35, SH, lod); blade(g, 1.40, 1.66, .026, .020, .009, lod, BRZ, .11); g.tube([[0,1.30,0],[0,1.42,0]], [.018,.014], (8,6,4)[lod], BRZ, Z); tassel(g, 1.32, lod, .13)
def lance(g, lod): shaft(g, -1.0, 1.75, SH, lod); blade(g, 1.80, 2.05, .023, .018, .009, lod, IRN, .10); g.tube([[0,1.70,0],[0,1.82,0]], [.018,.014], (8,6,4)[lod], IRN, Z); tassel(g, 1.72, lod, .12)
def pi_(g, lod): shaft(g, -.85, 1.10, SH*1.08, lod); blade(g, 1.13, 1.55, .024, .0195, .0065, lod, BRZ, .09, .05); g.tube([[0,1.03,0],[0,1.10,0],[0,1.14,0]], [.020,.022,.016], (8,6,4)[lod], BRZ, Z); g.solid([(-.045,1.115),(.045,1.115),(.036,1.14),(-.036,1.14)], .013, BRZ, Z, bevel=.7); tassel(g, 1.08, lod, .16)
def dao(g, lod): blade(g, .07, .70, .021, .024, .005, lod, IRN, .10, .0); jian.__wrapped__(g, lod) if 0 else None; g.tube([[0,-.08,0],[0,.02,0],[0,.075,0]], [.0135,.015,.0135], (8,6,4)[lod], HIDE, Z); g.tube([[0,-.10,0],[0,-.08,0]], [.021,.016], (8,6,4)[lod], BONE, Z); g.solid([(-.03,.062),(.03,.062),(.03,.078),(-.03,.078)], .012, IRN, Z, bevel=.7)
weapon('w_jian', jian); weapon('w_ji', ji); weapon('w_ge', geaxe); weapon('w_spear', spear); weapon('w_lance', lance); weapon('w_pi', pi_); weapon('w_dao', dao)
def crossbow(g, lod):   # stock along +Y (aim direction), bow limbs along X, top = +Z
    b = lambda x0,x1,y0,y1,z0,z1,rect: [g.grid(lambda u,v: np.array([x0+(x1-x0)*u,y0+(y1-y0)*v,z1]),1,1,rect,Z,True), g.grid(lambda u,v: np.array([x0+(x1-x0)*u,y0+(y1-y0)*v,z0]),1,1,rect,Z), g.grid(lambda u,v: np.array([x0,y0+(y1-y0)*v,z0+(z1-z0)*u]),1,1,rect,Z,True), g.grid(lambda u,v: np.array([x1,y0+(y1-y0)*v,z0+(z1-z0)*u]),1,1,rect,Z), g.grid(lambda u,v: np.array([x0+(x1-x0)*u,y0,z0+(z1-z0)*v]),1,1,rect,Z,True), g.grid(lambda u,v: np.array([x0+(x1-x0)*u,y1,z0+(z1-z0)*v]),1,1,rect,Z)]
    b(-.021,.021,-.16,.56,.030,.068,WOOD); b(-.023,.023,-.06,.045,.034,.076,BRZ); b(-.014,.014,-.035,-.005,-.045,.034,WOOD); b(-.005,.005,-.02,.0,.076,.110,BRZ); b(-.006,.006,.02,.034,-.012,.034,BRZ); b(-.028,.028,.50,.56,.024,.074,CORD); b(-.003,.003,.06,.52,.066,.072,BRZ)
    n = 5 if lod < 2 else 3
    for sx in (1,-1):
        ps = [[sx*x, .54-.62*(x/.62)**2*.38-.03*x, .05] for x in np.linspace(0,.60,n)]; g.tube(ps, list(np.interp(np.linspace(0,1,n),[0,1],[.019,.008])), (7,5,4)[lod], CORD if 0 else WOOD, Z, squash=(1,.6)); g.tube([ps[-1], [0, .05, .072]], [.0022,.0022], 3, BONE, Z)
    if lod < 2: g.tube([[0,.05,.079],[0,.50,.079]], [.0042]*2, 5, WOOD, Z); g.tube([[0,.50,.079],[0,.52,.079],[0,.555,.079]], [.0075,.006,.0005], 4, BRZ, Z)
weapon('w_xbow', crossbow)
def bow(g, lod):  # held in the left hand: shield bone. limbs along Y, arrow toward +Z
    n = (15,10,6)[lod]; t = np.linspace(-1,1,n); ps = [[0, .60*x, .055-.17*abs(x)**1.6+.16*max(0,abs(x)-.72)] for x in t]; g.tube(ps, [np.interp(abs(x),[0,.12,.5,1],[.017,.015,.0135,.006]) for x in t], (7,5,3)[lod], BONE, Z, squash=(1,.62)); g.tube([[0,-.09,.055],[0,.09,.055]], [.0195]*2, 6, HIDE, Z); g.tube([ps[0],[0,0,ps[0][2]-.02],ps[-1]], [.0016]*3, 3, CORD, Z)
weapon('w_bow', bow, 'shield')
def arrow(g, lod): g.tube([[0,-.35,0],[0,.33,0]], [.0042]*2, (5,4,3)[lod], WOOD, Z); g.tube([[0,.33,0],[0,.345,0],[0,.39,0]], [.0085,.007,.0004], 3, BRZ, Z); [g.grid(lambda u,v: np.array([np.sin(a)*(.003+.013*u*(1-.6*v)), -.34+.10*v, np.cos(a)*(.003+.013*u*(1-.6*v))]),1,1,BONE,Z) for a in (0,2.09,4.19)]
weapon('w_arrow', arrow)
# shields: face normal +Z in the shield bone frame
def shield(outline, rect, bulge, tex):
    o = np.array(outline); o = np.vstack([o, (o*[-1,1])[::-1]]); 
    def f(g, lod):
        q = o if lod < 2 else o[::2]; h = np.abs(q).max(0); prof = lambda p: bulge*(1-(p[:,0]/h[0])**2)+.018*np.exp(-(p[:,0]/.035)**2)*np.interp(np.abs(p[:,1])/h[1],[0,.8,1],[1,.6,.1]); n = len(q); rings = [q*k for k in (1,.72,.38,.06)]; x0,y0,x1,y1 = rect
        for back in (0,1):
            V = np.vstack([np.c_[r, prof(r)+.035-(.013 if back else 0)] for r in rings]); U = np.vstack([np.stack([(x0+6+(r[:,0]/h[0]*.5+.5)*(x1-x0-12))/N, 1-(y0+6+(.5-r[:,1]/h[1]*.5)*(y1-y0-12))/N],1) for r in rings])
            if back: U = np.stack([(4+(U[:,0]*N-x0)*.0+6)/N, U[:,1]],1); U[:,0] = (x0+7)/N
            T = [t for k in range(3) for i in range(n) for t in ((k*n+i,k*n+(i+1)%n,(k+1)*n+(i+1)%n),(k*n+i,(k+1)*n+(i+1)%n,(k+1)*n+i))]; ccw = area(q) > 0; g.add(V, U, T if ccw != bool(back) else [t[::-1] for t in T], Z)
        c = np.r_[q, q[:1]]; g.grid(lambda u, v: np.array([*c[int(round(u*n))], prof(c[int(round(u*n))][None])[0]+.022+.014*v]), n, 1, (x0,y0+2,x1,y0+12), Z, flip=area(q)>0); 
    return f
weapon('s_qin', shield([(0,.40),(.10,.385),(.155,.33),(.165,.25),(.135,.16),(.20,.10),(.262,.03),(.262,-.12),(.225,-.24),(.255,-.36),(.24,-.46),(0,-.47)], SHA, .03, 'arms'), 'shield', 'arms')
weapon('s_zhao', shield([(0,.44),(.15,.43),(.25,.40),(.27,.22),(.27,0),(.27,-.22),(.25,-.42),(.14,-.45),(0,-.46)], SHB, .045, 'arms'), 'shield', 'arms')
def quiv(lod_unused=None):
    for lod in (0,1,2):
        g = G(); w = one('chest'); a, b = np.array([-.10,.98,-.185]), np.array([.10,1.36,-.195]); g.tube([a,(a+b)/2,b], [.040,.046,.050], (10,7,5)[lod], HIDE, w); t = (b-a)/np.linalg.norm(b-a)
        for i in range((9,6,3)[lod]):
            o = np.array([np.cos(i*2.4),0,np.sin(i*2.4)])*.026*(i%3+.4)/2; p = b+o; g.tube([p-t*.02,p+t*.13], [.0035]*2, 3, WOOD, w, cap=False); g.grid(lambda u, v: p+t*(.045+.085*v)+np.array([np.cos(i),0,np.sin(i)])*(u-.5)*.024, 1, 1, BONE, w)
        out[f'quiver_l{lod}'] = g.save(f'quiver_l{lod}')
        g = G(); w = one('pelvis'); a, b = np.array([.185,1.04,.085]), np.array([.245,.60,-.36]); g.tube([a,(a+b)/2,b], [.021,.019,.016], (8,6,4)[lod], HIDE, w, squash=(1,.45)); g.tube([a+(a-b)*.0,a+(b-a)*.05],[.024]*2,(8,6,4)[lod],BRZ,w,squash=(1,.5)); g.tube([b+(a-b)*.05,b],[.020]*2,(8,6,4)[lod],BRZ,w,squash=(1,.5)); out[f'scab_l{lod}'] = g.save(f'scab_l{lod}')
if __name__ == '__main__': quiv()
print({k: v[1] for k, v in out.items()})
