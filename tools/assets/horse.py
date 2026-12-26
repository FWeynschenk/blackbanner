"""Horse from BlueMesh's 'HORSE [DRAFT HORSE]' (CC BY 4.0): bones merged to 22, coat made tintable, new mane, tail and Qin tack."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import mh, tex, bpy; from tex import smooth; from PIL import Image
W = os.environ['BB_WORK']; K = .82
HB = ['body','croup','neck1','neck2','head','fL1','fL2','fL3','fR1','fR2','fR3','hL1','hL2','hL3','hL4','hR1','hR2','hR3','hR4','tail1','tail2','tail3']; HI = {b:i for i,b in enumerate(HB)}
HP = [-1,0,0,2,3,0,5,6,0,8,9,1,11,12,13,1,15,16,17,1,19,20]
MAP = {'rootJoint':'body',5:'body',6:'body',7:'body',8:'croup',9:'body',10:'body',11:'body',12:'body',0:'neck1',1:'neck1',2:'neck2',3:'neck2',4:'head',25:'croup',31:'croup',32:'croup',26:'tail1',27:'tail1',28:'tail2',29:'tail2',30:'tail3',
  41:'body',42:'body',43:'fR1',45:'fR2',47:'fR3',44:'fL1',46:'fL2',48:'fL3',33:'hR1',35:'hR2',37:'hR3',39:'hR4',34:'hL1',36:'hL2',38:'hL3',40:'hL4'}
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=mh.DL+'/horse/725065392aad4b04b7a172f8cd965497.glb')
arm = [o for o in bpy.context.scene.objects if o.type=='ARMATURE'][0]
def bn(n): n = n.replace('_Armature',''); return 'rootJoint' if n=='rootJoint' or n.startswith('Armature_root') else 0 if n=='Bone' else int(n.split('.')[1])
g3 = lambda P: np.stack([-P[:,0], P[:,2]+1.26, P[:,1]-.02], 1)*K
heads = {bn(b.name): g3(np.array([arm.matrix_world@b.head_local]))[0] for b in arm.data.bones}
src = {'body':6,'croup':8,'neck1':0,'neck2':2,'head':4,'fR1':43,'fR2':45,'fR3':47,'fL1':44,'fL2':46,'fL3':48,'hR1':33,'hR2':35,'hR3':37,'hR4':39,'hL1':34,'hL2':36,'hL3':38,'hL4':40,'tail1':27,'tail2':29,'tail3':30}
J = np.array([heads[src[b]] for b in HB]); J[0] = [0, 1.16, .05]; J[1] = [0, 1.25, -.42]
VV, UU, TT, WW, n = [], [], [], [], 0
for nm in ('BASE LOW_0', 'Sphere_0'):
    o = bpy.data.objects[nm]; me = o.data; P = g3(np.array([o.matrix_world@v.co for v in me.vertices])); w = np.zeros((len(P), len(HB)))
    gi = {g.index: MAP.get(bn(g.name), 'head') for g in o.vertex_groups}
    for v in me.vertices:
        for g in v.groups: w[v.index, HI[gi[g.group]]] += g.weight
    if nm.startswith('Sphere'):   # eyes were exported unposed: refit them to the sockets
        c = P.mean(0); q = P-c; L = q[:,0] > 0; out = np.zeros_like(P)
        for s, m in ((1, L), (-1, ~L)): e = P[m]; r = (e-e.mean(0)); r = r/np.linalg.norm(r,axis=1).max(); out[m] = EYE*[s,1,1]+r*.026
        P = out; w[:] = 0; w[:, HI['head']] = 1
    else:
        hv = P[(P[:,2] > J[4][2]+.08) & (P[:,1] > J[4][1]-.35)]; EYE = np.array([.078, heads[4][1]+.015, heads[4][2]+.175])
    w /= np.maximum(w.sum(1, keepdims=True), 1e-6); me.calc_loop_triangles(); uv = me.uv_layers[0].data; tr = np.array([t.loops for t in me.loop_triangles]); li = np.array([l.vertex_index for l in me.loops]); uvs = np.array([d.uv for d in uv])
    key, inv = np.unique(np.column_stack([li, np.round(uvs*8192).astype(int)]), axis=0, return_inverse=True); inv = inv.ravel(); f = np.zeros(len(key), int); f[inv] = np.arange(len(inv))
    VV.append(P[key[:,0]]); UU.append(uvs[f]); TT.append(inv[tr]+n); WW.append(w[key[:,0]]); n += len(key)
B = VV[0]; BWt = WW[0]; print('verts', n, 'y', B[:,1].min(), B[:,1].max(), 'z', B[:,2].min(), B[:,2].max()); print({b: np.round(j,2).tolist() for b, j in zip(HB, J)})
np.savez(W+'/horse.npz', V=np.vstack(VV), U=np.vstack(UU), T=np.vstack(TT), W=np.vstack(WW), J=J)
# coat -> luminance with tint mask; eyes, gums, hooves and white socks keep their colour
im = [np.asarray(Image.open(f'{W}/Image_{i}.png').convert('RGB').resize((1024,1024), Image.LANCZOS), np.float32)/255 for i in range(3)]; c = tex.linear(im[0]); lum = c.mean(-1)
sat = (c.max(-1)-c.min(-1))/(c.max(-1)+1e-4); warm = smooth(.45, .62, sat)*(c[...,0] > c[...,2]*1.6)*(c[...,2] < .09); warm[430:620, 0:125] = 0; warm = tex.nd.gaussian_filter(warm.astype(np.float32), 1.5)
flat = lum/np.maximum(tex.nd.gaussian_filter(lum, 90), .01); hair = tex.noise3(np.stack([*np.mgrid[0:1024,0:1024]/2.2, np.zeros((1024,1024))], -1)*np.array([1,.35,1]), 4)
t = np.clip(lum/.060, .16, 1.5)*(.88+.24*hair)*.42; col = c*.9*(1-warm[...,None]) + t[...,None]*warm[...,None]
nm = im[2][...,:2]*2-1; h = tex.normal(hair*1.2, .5)[...,:2]; nm = nm*1.15+h*.25; nm /= np.maximum(1, np.linalg.norm(nm,axis=-1,keepdims=True)*1.02); ro = np.clip(im[1][...,1]*.55+.30, .42, .9); ro[430:620, 0:125] = .12
Image.fromarray(np.dstack([tex.u8(tex.srgb(col)), tex.u8(warm)])).save(W+'/horse_c.png'); Image.fromarray(np.dstack([tex.u8(nm*.5+.5), tex.u8(ro), tex.u8(ro*0)])).save(W+'/horse_n.png')
# ---- mane, tail, tack
import gear as Q
from scipy.spatial import cKDTree
tree = cKDTree(B); NBN = len(HB); hone = lambda b: np.eye(NBN)[HI[b]]; Q.NB = NBN
def nearw(p, k=6): return BWt[tree.query(p, k=k)[1]].mean(0)
rng = np.random.default_rng(2)
crest = []
for z in np.linspace(J[2][2]-.02, J[4][2]+.05, 14):
    m = (np.abs(B[:,2]-z) < .03) & (np.abs(B[:,0]) < .035) & (B[:,1] > 1.3); crest.append([0, B[m][:,1].max(), z])
crest = np.array(crest)
DY = np.linspace(0, .42, 15); HWT = []   # half width of the neck at each depth below the crest
for cz, cy in zip(crest[:,2], crest[:,1]):
    m = np.abs(B[:,2]-cz) < .035; row = [np.abs(B[m & (np.abs(cy-d-B[:,1]) < .022)][:,0]).max(initial=0) for d in DY]; row[0] = 0; HWT.append(np.maximum.accumulate(row))
HWT = np.array(HWT); HWT[1:-1] = (HWT[:-2]+2*HWT[1:-1]+HWT[2:])/4
def hug(z, d): i = np.interp(z, crest[:,2], range(len(crest))); a = int(min(i, len(crest)-2)); f = i-a; return np.interp(d, DY, HWT[a])*(1-f)+np.interp(d, DY, HWT[a+1])*f
def slab(z, dz=.045): m = (np.abs(B[:,2]-z) < dz) & (B[:,1] > .80) & (np.abs(B[:,0]) < .40) ; return B[m]
def ringat(z, off, y0=1.16):
    p = slab(z); th = np.linspace(0, 2*np.pi, 49); d = np.stack([np.sin(th), np.cos(th)], 1); r = ((p[:,:2]-[0,y0])@d.T).max(0)+off; r = (np.roll(r[:-1],1)+2*r[:-1]+np.roll(r[:-1],-1))/4; r = np.r_[r, r[0]]
    return lambda a: np.array([np.sin(a)*np.interp(a%(2*np.pi), th, r), y0+np.cos(a)*np.interp(a%(2*np.pi), th, r), z])
hd = (B[:,2] > J[4][2]+.02) & (B[:,1] > J[4][1]-.45); HV = B[hd]; poll = np.array([0, HV[HV[:,2] < J[4][2]+.10][:,1].max()-.05, J[4][2]+.03]); muz = np.array([0, HV[HV[:,2] > HV[:,2].max()-.06][:,1].mean(), HV[:,2].max()-.03]); ax = muz-poll; HL = np.linalg.norm(ax); ax /= HL; up = np.cross(ax, [1.,0,0]); up *= np.sign(up[1]+up[2])
def headring(t, off, tilt=0.0):
    c = poll+ax*HL*t; q = HV-c; m = np.abs(q@ax) < .035; cap = (q@up)[m & (np.abs(q[:,0]) < .03)].max(); m &= q@up < cap+.004; q = q[m]; c = c+up*((q@up).max()+(q@up).min())/2; q = HV[m]-c; th = np.linspace(0, 2*np.pi, 25); r = ((q@np.array([1,0,0]))[:,None]*np.sin(th)+(q@up)[:,None]*np.cos(th)).max(0)+off
    return lambda a: c+np.array([1.,0,0])*np.sin(a)*np.interp(a%(2*np.pi), th, r)+up*np.cos(a)*np.interp(a%(2*np.pi), th, r)
for lod in (0,1,2):
    g = Q.G(); m = (46,26,12)[lod]; wd = (.034,.05,.09)[lod]
    for i in range(m):
        s = i/(m-1); p = np.array([np.interp(s*13, range(14), crest[:,k]) for k in range(3)]); L = (.20+.10*np.sin(s*3.1))*rng.uniform(.8,1.15); side = 1 if rng.random() < .88 else -1; w = nearw(p); dx = rng.uniform(.8,1.1); j = rng.uniform(-.02,.02); nn = (4,3,2)[lod]
        def lock(u, v): z = p[2]+(u-.5)*2*wd*(1-.6*v**2)+j*v*2-.05*v; d = L*v**1.1; return np.array([side*(hug(z, d)+.010+.010*dx*v+.005*(1-abs(2*u-1))), np.interp(z, crest[:,2], crest[:,1])+.012*(1-v)-d, z])
        k = 2 if lod<1 else 1; w = np.array([nearw(lock(a, b)) for b in np.linspace(0,1,nn+1) for a in np.linspace(0,1,k+1)]); g.grid(lock, k, nn, Q.HAIR, w, flip=side<0)
    def roots(u, v):  # an unbroken bed of hair over the crest, so that no skin shows between the locks
        z = crest[0,2]+(crest[-1,2]-crest[0,2])*u; e = (v-.22)/.78; d = abs(e)*(.17+.035*np.sin(u*47)) if e > 0 else -e*.17; return np.array([(1 if e > 0 else -1)*(hug(z, d)+.007)*(abs(e) > 1e-6), np.interp(z, crest[:,2], crest[:,1])+.012-d, z])
    ku, kv = ((26,9),(14,9),(7,4))[lod]; g.grid(roots, ku, kv, Q.HAIR, np.array([nearw(roots(a, b)) for b in np.linspace(0,1,kv+1) for a in np.linspace(0,1,ku+1)]), flip=False)
    for i in range((7,4,2)[lod]):  # forelock
        a = (i/((7,4,2)[lod]-1)-.5)*.07; g.grid(lambda u, v: poll+np.array([a+(u-.5)*.03*(1-.8*v), .055-.02*v, .03])+ax*(.17*v)+up*(.045+.01*np.sin(v*3)), 1, 3 if lod<2 else 1, Q.HAIR, hone('head'), flip=True)
    m = (26,14,7)[lod]; t0 = J[HI['tail1']]+[0,.05,-.08]
    for i in range(m):
        an = i/m*2*np.pi; r0 = .028; L = rng.uniform(.72,.98); sp = rng.uniform(.05,.10)
        def tl(u, v): r = r0+sp*np.sin(min(1,v*1.25)*1.9)*.9; e = 1-v*.6; return np.array([np.sin(an)*r+(u-.5)*2*(.030,.045,.07)[lod]*np.cos(an)*(1-.8*v**3), t0[1]-L*v**1.15+.02*np.cos(an), t0[2]-.20*np.sin(min(1,v*1.6)*1.57)-.03*v+np.cos(an)*-r-(u-.5)*2*(.030,.045,.07)[lod]*-np.sin(an)*(1-.8*v**3)])
        k = (5,4,2)[lod]; w = np.array([hone('tail1')*max(0,1-v*2.5)+hone('tail2')*(1-abs(v*2.5-1) if v<.8 else 0)*1.0+hone('tail3')*max(0,(v-.4)/.6) for v in np.linspace(0,1,k+1) for _ in range(2)]); w /= w.sum(1,keepdims=True); g.grid(tl, 1, k, Q.HAIR, w)
    np.savez(f'{W}/mane_l{lod}.npz', V=np.vstack(g.V), U=np.vstack(g.U), T=np.vstack(g.T), W=np.vstack(g.W), J=J, tex='gear'); nt = sum(map(len, g.T))
    g = Q.G(); n = (18,12,7)[lod]; body = hone('body')
    zs = np.linspace(-.42, .12, (6,4,3)[lod]); R = [ringat(z, .018) for z in zs]
    def pad(u, v): k = min(len(zs)-1, int(round(v*(len(zs)-1)))); p = R[k]((u-.5)*3.5).copy(); e = abs(2*u-1); p[1] -= .0; return p
    g.grid(pad, n, len(zs)-1, Q.CLO, body, True)
    zs2 = np.linspace(-.34, .03, (7,5,3)[lod]); R2 = [ringat(z, .030) for z in zs2]
    def sad(u, v): k = min(len(zs2)-1, int(round(v*(len(zs2)-1)))); p = R2[k]((u-.5)*2.1).copy(); t = v; p[1] += (.050*smooth(.72,1,t)+.045*smooth(.25,0,t))*np.cos((u-.5)*2.4)**2+.012*np.cos((u-.5)*3); return p
    g.grid(sad, n, len(zs2)-1, Q.HIDE, body, True)
    def band(fn, w, h, rect, bw, nn=n): g.grid(lambda u, v: fn(u*2*np.pi, v), nn, 1, rect, bw)
    g1, g2 = ringat(-.04, .012), ringat(.01, .012); g.grid(lambda u, v: (g1 if v < .5 else g2)(u*2*np.pi), n+6, 1, Q.HIDE, body, True)
    # breast strap and crupper with bronze discs
    fr = B[(np.abs(B[:,1]-1.13) < .05) & (B[:,2] > .1) & (np.abs(B[:,0]) < .36)]; th = np.linspace(-1.9, 1.9, 33); dv = np.stack([np.sin(th), np.cos(th)],1); rr = ((fr[:,[0,2]]-[0,.15])@dv.T).max(0)+.012
    bs = lambda a, dy, o=0: np.array([np.sin(a)*(np.interp(a,th,rr)+o), 1.16+.06*abs(a)/1.9+dy, .15+np.cos(a)*(np.interp(a,th,rr)+o)])
    g.grid(lambda u, v: bs((u-.5)*3.7, -.02+.04*v), n, 1, Q.HIDE, body*.8+hone('neck1')*.2, True)
    if lod < 2:
        for a in np.linspace(-1.1,1.1,7): c = bs(a, -.005, .008); g.grid(lambda u, v: c+np.array([np.cos(a)*np.sin(u*6.283)*.017*v, np.cos(u*6.283)*.017*v, -np.sin(a)*np.sin(u*6.283)*.017*v])+np.array([np.sin(a),0,np.cos(a)])*.006*(1-v), 8, 1, Q.BRZ, body*.8+hone('neck1')*.2, True); g.grid(lambda u, v: c+np.array([np.cos(a)*(u-.5)*.03*(1+v), -.02-.075*v, 0])+np.array([np.sin(a),0,np.cos(a)])*.006, 1, 2, Q.TAS, body*.8+hone('neck1')*.2, True)
    H = hone('head')
    for t, wdt in ((.62,.022),(.13,.022)):
        a, b = headring(t-wdt/HL/2, .006), headring(t+wdt/HL/2, .006); g.grid(lambda u, v: (a if v<.5 else b)(u*2*np.pi), (12,9,6)[lod], 1, Q.HIDE, H, False)
    for s in (1,-1):
        a = headring(.13, .009)(s*1.75); b = headring(.62,.009)(s*1.65); c = headring(.80,.008)(s*1.75); m1 = (a+b)/2+[s*.022,0,0]
        for p, q in ((a,m1),(m1,b),(b,c)): dd = up*.010; g.add([p-dd,p+dd,q+dd,q-dd], [[(772)/1024,1-300/1024],[(790)/1024,1-300/1024],[(790)/1024,1-440/1024],[(772)/1024,1-440/1024]], [(0,1,2),(0,2,3),(0,2,1),(0,3,2)], H)
        g.tube([c+[0,0,-.03],c,c+[0,0,.03]], [.006,.007,.006], 5, Q.BRZ, H)
        k = (8,5,3)[lod]; e = np.array([s*.05, 1.52, .06]); pts = [c*(1-t)+e*t+np.array([s*.10*np.sin(t*3.1), -.10*np.sin(t*3.1), 0]) for t in np.linspace(0,1,k+1)]; n0 = len(g.V); g.tube(pts, [.006]*(k+1), 4, Q.HIDE, H, cap=False)
        tt = np.repeat(np.linspace(0,1,k+1), 5); g.W[-1] = np.array([hone('head')*max(0,1-t*2)+hone('neck2')*(1-abs(2*t-1))*.6+hone('neck1')*(1-abs(2*t-1))*.4+hone('body')*max(0,t*2-1) for t in tt])
    np.savez(f'{W}/tack_l{lod}.npz', V=np.vstack(g.V), U=np.vstack(g.U), T=np.vstack(g.T), W=np.vstack(g.W), J=J, tex='gear'); print(lod, 'mane', nt, 'tack', sum(map(len, g.T)))
