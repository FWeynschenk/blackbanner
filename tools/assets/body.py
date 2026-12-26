"""Soldier body: cloth-simulated tunic, wrapped trousers, shoes, gripping hands. Bakes hi -> low into one atlas."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import mh, bl, tex, bpy
from tex import smooth
from PIL import Image
from scipy.spatial import cKDTree
W = os.environ['BB_WORK']; N = 2048
V0 = mh.curl_hands(mh.human({'macrodetails/asian-male-young':1, 'macrodetails/universal-male-young-averagemuscle-averageweight':.7, 'macrodetails/universal-male-young-maxmuscle-averageweight':.3}))
V, J = mh.scale(V0, mh.joints(V0)); B = mh.base(); BI = mh.BI
F = [f for f, g in zip(B[2], B[4]) if g == 'body']; FT = [f for f, g in zip(B[3], B[4]) if g == 'body']
WT = mh.weights(len(V)); body = np.unique([i for f in F for i in f]); tree = cKDTree(V[body])
def seg(m): return [f for f in F if all(m[i] for i in f)]
def ids(FF, A=V):
    u, inv = np.unique(np.array(FF).ravel(), return_inverse=True); return A[u], inv.reshape(-1, 4), u
def vnorm(P, Q):
    n = np.zeros_like(P); a = np.cross(P[Q[:,2]]-P[Q[:,0]], P[Q[:,3]]-P[Q[:,1]])
    for k in range(4): np.add.at(n, Q[:,k], a)
    return n / (np.linalg.norm(n, axis=1, keepdims=True)+1e-12)
def ring_mesh(rings, cap=True):
    n = len(rings[0]); P = [p for r in rings for p in r]; Q = [(j*n+i, j*n+(i+1)%n, (j+1)*n+(i+1)%n, (j+1)*n+i) for j in range(len(rings)-1) for i in range(n)]
    if cap:
        for r, s in ((0, 1), (len(rings)-1, 0)):
            c = len(P); P.append(np.mean(rings[r], 0)); Q += [((r*n+i), (r*n+(i+1)%n), c) if s else ((r*n+(i+1)%n), (r*n+i), c) for i in range(n)]
    return np.array(P), Q
def sel(o): 
    for x in bpy.context.scene.objects: x.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
def apply_all(o):
    sel(o)
    for m in list(o.modifiers): bpy.ops.object.modifier_apply(modifier=m.name)
def verts(o): a = np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get('co', a); return bl.y(a.reshape(-1, 3))
def setv(o, P): o.data.vertices.foreach_set('co', bl.z(P).ravel()); o.data.update()
def remesh(o, s, sm=4):
    m = o.modifiers.new('r', 'REMESH'); m.mode = 'VOXEL'; m.voxel_size = s; m.use_smooth_shade = True
    if sm: m = o.modifiers.new('s', 'SMOOTH'); m.factor = .5; m.iterations = sm
    apply_all(o)
def delverts(o, mask):
    import bmesh; b = bmesh.new(); b.from_mesh(o.data); b.verts.ensure_lookup_table(); bmesh.ops.delete(b, geom=[b.verts[i] for i in np.nonzero(mask)[0]], context='VERTS'); b.to_mesh(o.data); b.free()
bl.reset(); sc = bpy.context.scene
UA, FA, HA = (J[BI[b+'L']] for b in ('uarm', 'farm', 'hand')); WAIST = 1.0; HEM = .47
# ---- tunic: torso shell + sleeves + flared skirt, voxel-merged then simulated
def rings_torso():
    R = []
    for y in np.linspace(1.375, HEM, 30):
        an = np.linspace(0, 2*np.pi, 48, endpoint=False)
        if y > .84:
            m = (np.abs(V[body][:,1]-y) < .03) & (np.abs(V[body][:,0]) < (.19 if y > 1.2 else .20)); p = V[body][m]; c = np.array([0, (p[:,2].min()+p[:,2].max())/2])
            d = np.stack([np.sin(an), np.cos(an)], 1); r = ((p[:,[0,2]]-c) @ d.T).max(0) + .022
            rx = np.stack([d[:,0]*r, d[:,1]*r], 1)*(.985)
            last = (c, r)
        else:
            c, r0 = last; t = (.84-y)/(.84-HEM); r = r0*1.02 + t*np.interp(np.abs(np.sin(an)), [0,1], [.105,.085]); d = np.stack([np.sin(an), np.cos(an)], 1); rx = d*r[:,None]
        R.append(np.stack([rx[:,0], np.full(48, y), rx[:,1]+c[1]], 1))
    return R
P, Q = ring_mesh(rings_torso()); parts = [(P, Q)]
for s in (1, -1):
    pts = [J[BI['uarmL']]*[.72,1,1]+[0,-.01,0], UA, UA*.5+FA*.5, FA, FA*.5+HA*.5, FA*.12+HA*.88]; rad = [.098, .092, .080, .074, .066, .056]; R = []
    for i, (p, r) in enumerate(zip(pts, rad)):
        t = (pts[min(i+1, 5)] - pts[max(i-1, 0)]); t /= np.linalg.norm(t); a = np.cross(t, [0,0,1.]); a /= np.linalg.norm(a); b = np.cross(t, a)
        R.append(np.array([p + (a*np.cos(x) + b*np.sin(x))*r for x in np.linspace(0, 2*np.pi, 20, endpoint=False)])*[s,1,1])
    P, Q = ring_mesh(R if s > 0 else [r[::-1] for r in R]); parts.append((P, Q))
PP, QQ, n = [], [], 0
for P, Q in parts: PP.append(P); QQ += [tuple(i+n for i in q) for q in Q]; n += len(P)
tun = bl.mesh('tunic', np.vstack(PP), QQ); remesh(tun, .0095, 6)
P = verts(tun); wrist = lambda P: np.minimum(*[((P-(FA*.12+HA*.88)*[s,1,1]) @ ((FA-HA)/np.linalg.norm(FA-HA)*[s,1,1])) for s in (1,-1)] + [np.full(len(P), 9.)][:0]) 
cut = (P[:,1] < HEM+.006) | (P[:,1] > 1.362)
for s in (1,-1):
    d = (P-(FA*.12+HA*.88)*[s,1,1]) @ ((FA-HA)/np.linalg.norm(FA-HA)*[s,1,1]); cut |= (d < .006) & (P[:,0]*s > .3)
delverts(tun, cut)
# colliders: slightly thickened body
Pb, Qb, _ = ids(F, V); col = bl.mesh('col', Pb + vnorm(Pb, Qb)*.004, Qb); c = col.modifiers.new('c', 'COLLISION'); col.collision.thickness_outer = .004; col.collision.cloth_friction = 12
P = verts(tun); g = tun.vertex_groups.new(name='pin')
for i in np.nonzero((np.abs(P[:,1]-WAIST) < .012) | (P[:,1] > 1.345))[0]: g.add([int(i)], 1, 'REPLACE')
m = tun.modifiers.new('cl', 'CLOTH'); s = m.settings; s.quality = 6; s.mass = .32; s.tension_stiffness = 18; s.compression_stiffness = 18; s.shear_stiffness = 8; s.bending_stiffness = .35; s.vertex_group_mass = 'pin'; s.shrink_min = -.13; s.air_damping = 2.5
m.collision_settings.collision_quality = 3; m.collision_settings.distance_min = .004; m.collision_settings.use_self_collision = False; m.point_cache.frame_end = 45
for f in range(1, 46): sc.frame_set(f)
sel(tun); bpy.ops.object.modifier_apply(modifier='cl'); P = verts(tun); print('tunic', len(P), P.min(0), P.max(0))
# belt cinch, thickness, hem weight
x = np.abs(P[:,1]-WAIST); k = smooth(.05, .0, x)*(np.abs(P[:,0]) < .24); cen = np.array([0, WAIST, P[(x<.02)&(np.abs(P[:,0])<.22)][:,2].mean()]); P[:,[0,2]] = P[:,[0,2]] - (P[:,[0,2]]-cen[[0,2]])*(k*.05)[:,None]; setv(tun, P)
so = tun.modifiers.new('so', 'SOLIDIFY'); so.thickness = .007; so.offset = 0; sm = tun.modifiers.new('sm', 'SMOOTH'); sm.factor = .4; sm.iterations = 2; apply_all(tun)
objs = {'tunic': tun}
# ---- trousers (wrapped shins)
leg = (V[:,1] < .60) & (V[:,1] > .075) & (np.abs(V[:,0]) < .30); PL, QL, _ = ids(seg(leg)); nn = vnorm(PL, QL); yy = PL[:,1]
r = .016 + .012*smooth(.36, .44, yy) - .022*smooth(.44, .54, yy); PL = PL + nn*r[:,None]; tr = bl.mesh('trs', PL, QL); su = tr.modifiers.new('su', 'SUBSURF'); su.levels = 3; apply_all(tr); P = verts(tr); n3 = np.empty(len(P)*3); tr.data.vertices.foreach_get('normal', n3); n3 = bl.y(n3.reshape(-1, 3))
an = np.arctan2(P[:,0]-np.sign(P[:,0])*.16, P[:,2]); w = (P[:,1]*26 + an/(2*np.pi)*np.sign(P[:,0])) % 1; wr = (np.minimum(smooth(0,.12,w), smooth(1,.8,w))*.0045 + w*.002)*smooth(.40,.37,P[:,1]); fo = (tex.fbm3(P*[16,34,16], 3, 4)-.5)*.022*smooth(.36,.44,P[:,1])
setv(tr, P + n3*(wr+fo)[:,None]); objs['trs'] = tr
# ---- shoes: puffed foot, square toe
ft = (V[:,1] < .115) & (np.abs(V[:,0]) < .4); PS, QS, _ = ids(seg(ft)); PS = PS + vnorm(PS, QS)*.010; zz = PS[:,2].max()
sh = bl.mesh('shoe', PS, QS); so = sh.modifiers.new('so', 'SOLIDIFY'); so.thickness = .012; so.offset = 0; remesh(sh, .0055, 26); P = verts(sh); P[:,1] = np.where(P[:,1] < .008, .008+(P[:,1]-.008)*.2, P[:,1]); P[:,1] += .0; setv(sh, P); objs['shoe'] = sh
# ---- hands
hm = np.zeros(len(V), bool)
for S in 'LR': hm |= WT[:, BI['hand'+S]] > .02
PH, QH, uh = ids(seg(hm)); ha = bl.mesh('hand', PH, QH); su = ha.modifiers.new('su', 'SUBSURF'); su.levels = 2; apply_all(ha); objs['hand'] = ha
# ---- belt with bronze hook
P = verts(tun); R = []; an = np.linspace(0, 2*np.pi, 56, endpoint=False)
q = P[(np.abs(P[:,1]-WAIST) < .02) & (np.abs(P[:,0]) < .23)]; d = np.stack([np.sin(an), np.cos(an)], 1); rad = ((q[:,[0,2]]-cen[[0,2]]) @ d.T).max(0) + .003
for y, o in ((-.024,-.004),(-.022,.003),(-.008,.0045),(.008,.0045),(.022,.003),(.024,-.004)): R.append(np.stack([d[:,0]*(rad+o), np.full(56, WAIST+y), cen[2]+d[:,1]*(rad+o)], 1)[::1])
Pb2, Qb2 = ring_mesh(R[::-1], False); objs['belt'] = bl.mesh('belt', Pb2, Qb2)
fz = cen[2] + rad[0] + .008; bu = []
for i, y in enumerate(np.linspace(-1, 1, 9)): 
    bu.append(np.array([[ .036*y, WAIST + np.cos(a)*np.interp(abs(y),[0,.7,1],[.016,.011,.002]), fz + np.sin(a)*.007 - .004*y*y] for a in np.linspace(0, 2*np.pi, 12, endpoint=False)]))
Pk, Qk = ring_mesh(bu); objs['hook'] = bl.mesh('hook', Pk, Qk)
# ---- low poly copies, atlas, bake
ID = {'tunic':(1,0,0), 'trs':(0,1,0), 'shoe':(0,0,1), 'hand':(1,1,0), 'belt':(0,1,1), 'hook':(1,0,1)}; TARGET = {'tunic':3600, 'trs':1300, 'shoe':700, 'hand':2200, 'belt':336, 'hook':160}
lows = []; mats = {}
for k, o in objs.items():
    mt = bpy.data.materials.new(k); mt.use_nodes = True; e = mt.node_tree.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value = (*ID[k], 1); mats[k] = (mt, e); o.data.materials.clear(); o.data.materials.append(mt)
    l = o.copy(); l.data = o.data.copy(); l.name = 'low_'+k; sc.collection.objects.link(l); l.data.materials.clear()
    tris = sum(len(p.vertices)-2 for p in l.data.polygons); dm = l.modifiers.new('d', 'DECIMATE'); dm.ratio = min(1, TARGET[k]/tris); dm.use_collapse_triangulate = True; apply_all(l); lows.append(l)
    # texel density: hands get more room
for x in sc.objects: x.select_set(x in lows)
bpy.context.view_layer.objects.active = lows[0]; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=.003); bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode='OBJECT')
for l, k in zip(lows, objs):
    f = {'hand':2.0, 'hook':1.6, 'shoe':1.1}.get(k, 1); a = np.empty(len(l.data.loops)*2, np.float32); l.data.uv_layers[0].data.foreach_get('uv', a); l.data.uv_layers[0].data.foreach_set('uv', a*f)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.pack_islands(margin=.003, rotate=True); bpy.ops.object.mode_set(mode='OBJECT')
col.hide_render = True; sc.render.engine = 'CYCLES'; sc.cycles.use_denoising = False
lm = bpy.data.materials.new('low'); lm.use_nodes = True; tn = lm.node_tree.nodes.new('ShaderNodeTexImage'); lm.node_tree.nodes.active = tn
for l in lows: l.data.materials.append(lm)
def bake(kind, n, samples, **kw):
    im = bpy.data.images.new(kind, n, n, float_buffer=True, alpha=False); im.colorspace_settings.name = 'Non-Color'; tn.image = im; sc.cycles.samples = samples; sc.render.bake.use_selected_to_active = True; sc.render.bake.cage_extrusion = .012; sc.render.bake.max_ray_distance = .03; sc.render.bake.margin = 8
    first = True
    for l, (k, o) in zip(lows, objs.items()):
        for x in sc.objects: x.select_set(False)
        o.select_set(True); l.select_set(True); bpy.context.view_layer.objects.active = l; hid = [x for x in lows]; 
        for x in hid: x.hide_render = x is not l
        sc.render.bake.use_clear = first; first = False; bpy.ops.object.bake(type=kind, use_clear=sc.render.bake.use_clear, **kw)
    a = np.empty(n*n*4, np.float32); im.pixels.foreach_get(a); return a.reshape(n, n, 4)[::-1, :, :3]
nor = bake('NORMAL', N, 1); ao = bake('AO', N//2, 40)[...,0]; posi = bake('POSITION', N, 1); posi = np.stack([posi[...,0], posi[...,2], -posi[...,1]], -1)
nrmW = bake('NORMAL', N//2, 1, normal_space='OBJECT') if False else None
for k,(mt,e) in mats.items(): mt.node_tree.links.new(e.outputs[0], [n for n in mt.node_tree.nodes if n.type=='OUTPUT_MATERIAL'][0].inputs[0])
idm = bake('EMIT', N, 1); np.savez_compressed(f'{W}/bodybake.npz', nor=nor.astype(np.float16), ao=ao.astype(np.float16), pos=posi.astype(np.float16), id=idm.astype(np.float16))
VV, UU, TT, WW, PT, n = [], [], [], [], [], 0
for l, k in zip(lows, objs):
    me = l.data; P = verts(l); li = np.empty(len(me.loops), int); me.loops.foreach_get('vertex_index', li); uv = np.empty(len(li)*2); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    key, inv = np.unique(np.column_stack([li, np.round(uv*8192).astype(int)]), axis=0, return_inverse=True); inv = inv.ravel(); pv = P[key[:,0]]; first = np.zeros(len(key), int); first[inv] = np.arange(len(inv))
    d, i = tree.query(pv, k=10); w = 1/(d+.004)**2; w /= w.sum(1, keepdims=True); wt = (WT[body][i]*w[...,None]).sum(1)
    if k == 'tunic':   # skirt: thigh follow + front/back helper bones
        t = smooth(.93, .70, pv[:,1])*(np.abs(pv[:,0]) < .32)*smooth(1.0,.9,pv[:,1]); sL = smooth(-.10, .10, pv[:,0]); fr = smooth(-.10, .10, pv[:,2]-J[0][2]); mid = smooth(.13, .02, np.abs(pv[:,0]))
        q = np.zeros_like(wt); lf = .52*(1-.45*mid); q[:,BI['thighL']] = lf*sL; q[:,BI['thighR']] = lf*(1-sL); q[:,BI['skirtF']] = (1-lf)*fr; q[:,BI['skirtB']] = (1-lf)*(1-fr); base = np.zeros_like(wt); base[:,0] = 1
        q = q*t[:,None] + base*(1-t)[:,None]; m = smooth(1.02, .93, pv[:,1])*(np.abs(pv[:,0]) < .33); wt = wt*(1-m)[:,None] + q*m[:,None]
    if k in ('belt', 'hook'): wt[:] = 0; wt[:,0] = .6; wt[:,1] = .4
    if k == 'shoe': a = pv[:,0] > 0; wt[:] = 0; wt[a, BI['footL']] = 1; wt[~a, BI['footR']] = 1
    VV.append(pv); UU.append(uv[first]); TT.append(inv.reshape(-1, 3)+n); WW.append(wt); PT += [list(objs).index(k)]*len(pv); n += len(pv); print(k, len(inv)//3, len(pv))
np.savez(f'{W}/body.npz', V=np.vstack(VV), U=np.vstack(UU), T=np.vstack(TT), W=np.vstack(WW), J=J, part=np.array(PT)); print('ok')
