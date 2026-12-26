"""Compose the body atlas (albedo + tint mask, normal/rough/metal) from the bake and scanned fabrics."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import mh, tex; from tex import smooth; from PIL import Image; from scipy.spatial import cKDTree
W = os.environ['BB_WORK']; PH = mh.DL + '/ph/'; N = 2048
b = np.load(W+'/bodybake.npz'); nor, pos, idm = (b[k].astype(np.float32) for k in ('nor','pos','id')); ao = np.asarray(Image.fromarray(b['ao'].astype(np.float32)).resize((N,N), Image.BICUBIC))
ids = np.round(idm); d = np.load(W+'/body.npz'); mask = tex.raster(d['U'][d['T']], d['V'][d['T']], N)[1]
posp = tex.pad(pos, mask & (np.abs(pos).sum(-1) > 1e-4)); nor = tex.pad(nor, mask); ids = tex.pad(ids, mask); ao = tex.pad(ao, mask)
is_ = lambda *c: (ids == np.array(c)).all(-1)
def tile(name, k, rep):
    im = np.asarray(Image.open(f'{PH}{name}_{k}.jpg').convert('RGB'), np.float32)/255; h, w = im.shape[:2]; g = np.mgrid[0:N, 0:N]*rep/N; return im[(g[0]*w).astype(int) % h, (g[1]*w).astype(int) % w]
def lum(a): return tex.linear(a).mean(-1)
def rel(a): l = lum(a); return l/l.mean()
n1 = tex.fbm3(posp*9, 4, 1); n2 = tex.fbm3(posp*40, 3, 2); y = posp[...,1]
col = np.full((N,N,3), .3, np.float32); al = np.zeros((N,N), np.float32); ro = np.full((N,N), .9, np.float32); me = np.zeros((N,N), np.float32); dn = np.zeros((N,N,2), np.float32)
lin, lnn = rel(tile('rough_linen','diff',5)), tile('rough_linen','nor',5)[...,:2]*2-1
lea, lea2 = rel(tile('brown_leather','diff',3)), tile('brown_leather','nor',3)[...,:2]*2-1
wear = .72+.56*n1
m = is_(1,0,0); col[m] = ((.34*lin*wear)[...,None]*np.ones(3))[m]; al[m] = 1; dn[m] = lnn[m]*.8
trim = m & ((y < .470+.03) | (np.linalg.norm(np.abs(posp[...,[0]])-0,axis=-1) > .443)); col[trim] *= .55
m = is_(0,1,0); wrap = y < .385; c = np.where(wrap[...,None], np.array([.21,.17,.125]), np.array([.13,.105,.085]))*(lin*wear)[...,None]; col[m] = c[m]; dn[m] = lnn[m]
m = is_(0,0,1); col[m] = (np.array([.055,.040,.030])*(lea*wear)[...,None])[m]; ro[m] = .7; dn[m] = lea2[m]; sole = m & (y < .014); col[sole] = [.10,.08,.055]
m = is_(0,1,1); col[m] = (np.array([.045,.030,.022])*(lea*wear)[...,None])[m]; ro[m] = .55; dn[m] = lea2[m]
m = is_(1,0,1); col[m] = (np.array([.52,.34,.14])*(wear)[...,None])[m]; ro[m] = .38; me[m] = .9
# hands sample the MakeHuman skin photo through nearest base-mesh UV
B = mh.base(); V0 = mh.curl_hands(mh.human({'macrodetails/asian-male-young':1, 'macrodetails/universal-male-young-averagemuscle-averageweight':.7, 'macrodetails/universal-male-young-maxmuscle-averageweight':.3})); V = mh.scale(V0)
sk = Image.open(mh.SYS+'skins/young_asian_male/young_lightskinned_male_diffuse3.png').convert('RGB'); sk = tex.linear(np.asarray(sk, np.float32)/255); S = sk.shape[0]
FB = [(f,t) for f,t,g in zip(B[2],B[3],B[4]) if g=='body' and min(abs(V[i][0]) for i in f) > .36]
smp = []; suv = []
for f, t in FB:
    q, u = V[f], B[1][t]
    for a in np.linspace(.06,.94,6):
        for c in np.linspace(.06,.94,6): w = np.array([(1-a)*(1-c), a*(1-c), a*c, (1-a)*c]); smp.append(w@q); suv.append(w@u)
m = is_(1,1,0); dd, ii = cKDTree(np.array(smp)).query(posp[m], k=4); w = 1/(dd+1e-4)**2; w /= w.sum(1,keepdims=True); px = np.array(suv)[ii]
c4 = sk[np.clip(((1-px[...,1])*S).astype(int),0,S-1), np.clip((px[...,0]*S).astype(int),0,S-1)]; h = (c4*w[...,None]).sum(1)*np.array([.70,.58,.50])*(.75+.5*n1[m])[:,None]
grime = smooth(.52,.72,n2)[m][:,None]; col[m] = h*(1-.4*grime); ro[m] = .6; hl = np.zeros((N,N),np.float32); hl[m] = h.mean(-1); hl = tex.normal(hl-tex.nd.gaussian_filter(hl,5), 60, False)[...,:2]; dn[m] = hl[m]
# road dust and mud rise from the ground
mud = np.clip(smooth(.62,.02,y)*1.15*(.35+1.1*n1) + .55*smooth(.50,.47,y)*n1*is_(1,0,0), 0, .85); mc = np.array([.17,.125,.08])*(.6+.8*n2)[...,None]
col = col*(1-mud[...,None]) + mc*mud[...,None]; al *= 1-mud; ro = np.maximum(ro, mud*.95)
col *= (.35+.65*np.clip(ao,0,1)**1.2)[...,None]
nx = nor[...,:2]*2-1 + dn*.55; nx = nx/np.maximum(1, np.linalg.norm(nx,axis=-1,keepdims=True)*1.02)
Image.fromarray(np.dstack([tex.u8(tex.srgb(col)), tex.u8(al)])).save(W+'/body_c.png'); Image.fromarray(np.dstack([tex.u8(nx*.5+.5), tex.u8(ro), tex.u8(me)])).save(W+'/body_n.png')
