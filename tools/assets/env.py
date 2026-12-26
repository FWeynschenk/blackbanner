"""World assets. env.py sky | ground | rocks | tree:<name> | pack"""
import sys, os, json, gzip, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import tex, mh; from PIL import Image
W = os.environ['BB_WORK']; PM = mh.DL+'/phm/'; PH = mh.DL+'/ph/'; OUT = os.path.join(os.path.dirname(__file__), '../../assets/'); os.makedirs(OUT+'env', exist_ok=True)
SKY = {'day':'kloofendal_48d_partly_cloudy_puresky', 'mist':'kloofendal_28d_misty_puresky', 'dusk':'industrial_sunset_02_puresky'}
GROUND = ['leafy_grass','grass_path_2','dry_ground_rocks','brown_mud_02','rock_face_03','coast_sand_01','forest_leaves_02','defense_wall_02']
TREES = {'jac':('jacaranda_tree',.62,2200,5000), 'fir':('fir_sapling_medium',1.45,2200,5200), 'elm':('tree_small_02',1.9,2000,3600)}
def hdr(p):
    b = open(p,'rb').read(); i = b.index(b'\n\n')+2; j = b.index(b'\n', i); _, h, _, w = b[i:j].split(); h, w = int(h), int(w); d = np.frombuffer(b, np.uint8, offset=j+1); o = 0; out = np.empty((h, 4, w), np.uint8)
    for y in range(h):
        o += 4
        for c in range(4):
            x = 0; r = out[y, c]
            while x < w:
                n = int(d[o])
                if n > 128: r[x:x+n-128] = d[o+1]; x += n-128; o += 2
                else: r[x:x+n] = d[o+1:o+1+n]; x += n; o += 1+n
    out = out.transpose(0,2,1).astype(np.float32); return out[...,:3]*np.exp2(out[...,3:]-136)
def sky():
    info = {}
    for k, n in SKY.items():
        a = hdr(f'{PM}{n}.hdr'); h, w = a.shape[:2]; l = a.mean(-1); y, x = np.unravel_index(np.argmax(tex.nd.gaussian_filter(l, 3)), l.shape); th = (y+.5)/h*np.pi; ph = (x+.5)/w*2*np.pi
        up = a[:h//2]; wt = np.sin((np.arange(h//2)+.5)/h*np.pi)[:,None,None]; cl = np.minimum(up, np.percentile(l[:h//2], 99.5)); amb = (cl*wt).sum((0,1))/wt.sum()/w*1; sun = (np.maximum(up-cl,0)*wt).sum((0,1))*(np.pi/h)*(2*np.pi/w); hz = a[int(h*.485):int(h*.5)].mean((0,1))
        ex = .35/amb.mean(); a = a*ex; e = (a/(1+a))**(1/2.2); Image.fromarray(tex.u8(e[:int(h*.53)])).save(f'{OUT}env/sky_{k}.webp', quality=90, method=6)   # reinhard + gamma, upper part only
        info[k] = dict(az=round(ph,4), el=round(np.pi/2-th,4), sun=np.round(sun*ex,3).tolist(), amb=np.round(amb*ex,3).tolist(), hz=np.round(hz*ex,3).tolist()); print(k, info[k])
    json.dump(info, open(W+'/sky.json','w'))
def ground():
    for i, n in enumerate(GROUND):
        d, nn, arm, dp = (Image.open(f'{PH}{n}_{k}.jpg') for k in ('diff','nor','arm','disp')); s = (1024,1024); d.convert('RGB').resize(s, Image.LANCZOS).save(f'{OUT}env/g{i}_c.webp', quality=84, method=6); r, g, _ = nn.convert('RGB').resize(s, Image.LANCZOS).split(); ro = arm.convert('RGB').split()[1].resize(s, Image.LANCZOS)
        h = np.asarray(dp.convert('L').resize(s, Image.LANCZOS), np.float32); h = np.clip((h-np.percentile(h,1))/(np.percentile(h,99)-np.percentile(h,1)+1), 0, 1); hh = Image.fromarray(tex.u8(h)); Image.merge('RGB', (r, g, hh)).save(f'{OUT}env/g{i}_n.webp', quality=84, method=6); print(n, np.asarray(ro).mean())
def load(n):
    import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=f'{PM}{n}/{n}.gltf'); return bpy, [o for o in bpy.context.scene.objects if o.type=='MESH']
def arr(o):
    me = o.data; me.calc_loop_triangles(); P = np.empty(len(me.vertices)*3); me.vertices.foreach_get('co', P); P = P.reshape(-1,3)[:, [0,2,1]]*[1,1,-1]; n = len(me.loop_triangles); T = np.empty(n*3, int); me.loop_triangles.foreach_get('vertices', T); L = np.empty(n*3, int); me.loop_triangles.foreach_get('loops', L); mi = np.empty(n, int); me.loop_triangles.foreach_get('material_index', mi); uv = np.empty(len(me.loops)*2); me.uv_layers[0].data.foreach_get('uv', uv); return P, T.reshape(-1,3), uv.reshape(-1,2)[L].reshape(-1,3,2), mi
def dec(bl, P, T, UVc, target):
    import bpy; u, inv = np.unique(T, return_inverse=True); bl.reset(); key, iu = np.unique(UVc.reshape(-1,2), axis=0, return_inverse=True); o = bl.mesh('m', P[u], inv.reshape(-1,3), key, iu.reshape(-1,3)); m = o.modifiers.new('d','DECIMATE'); m.ratio = min(1, target/len(T)); m.use_collapse_triangulate = True; bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.modifier_apply(modifier='d')
    P2, T2, U2, _ = arr(o); return P2, T2, U2
def flat(P, T, U): k, inv = np.unique(np.concatenate([P[T].reshape(-1,3), U.reshape(-1,2)], 1).round(5), axis=0, return_inverse=True); return k[:,:3], k[:,3:], inv.reshape(-1,3)
def rocks():
    import bl
    for name, n, idx, s, layer in (('rockA','namaqualand_boulder_03',0,1,6),('rockC','rock_moss_set_01',0,1,8),('rockD','rock_moss_set_01',3,1,8),('rockE','rock_moss_set_01',4,1,8)):
        bpy, obs = load(n); P, T, U, mi = arr(obs[idx]); P = P*s; P -= [(P[:,0].min()+P[:,0].max())/2, P[:,1].min()+.12, (P[:,2].min()+P[:,2].max())/2]
        for l, t in enumerate((2400,320)): V, UU, TT = flat(*dec(bl, P, T, U, t)); np.savez(f'{W}/env_{name}_{l}.npz', V=V, U=UU, T=TT, L=np.full(len(V), layer), K=np.zeros(len(V))); 
        print(name, P.min(0).round(2), P.max(0).round(2))
    for name, n, layer in (('shrubA','shrub_03',9),('shrubB','shrub_04',10),('weed','weed_plant_02',11)):
        bpy, obs = load(n); VV, UU, TT, c = [], [], [], 0; rng = np.random.default_rng(1)
        for i, (P, T, U, mi) in enumerate([arr(o) for o in obs[:4]]):
            P = P-[P[:,0].mean(),0,P[:,2].mean()]; r = min(1, 900/len(T)); P, T, U = dec(bl, P, T, U, 900) if len(T) > 1000 else (P, T, U); a = i*1.9; R = np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); V, U2, T2 = flat(P@R.T*2.0+[np.sin(a)*.18,0,np.cos(a)*.18], T, U); VV.append(V); UU.append(U2); TT.append(T2+c); c += len(V)
        V = np.vstack(VV); np.savez(f'{W}/env_{name}_0.npz', V=V, U=np.vstack(UU), T=np.vstack(TT), L=np.full(c, layer), K=np.ones(c)); print(name, c, sum(map(len,TT)), V.min(0).round(2), V.max(0).round(2))
def tree(k):
    import bl; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    n, s, bark, leaves = TREES[k]; ti = list(TREES).index(k); bpy, obs = load(n); o = obs[0]; mats = [m.name for m in o.data.materials]; P, T, U, mi = arr(o); P = (P-[0,P[:,1].min(),0])*s; leaf = np.array(['leaves' in m or 'twigs' in m for m in mats])[mi]; print(k, mats, len(T), leaf.sum(), P.min(0).round(1), P.max(0).round(1))
    tx = f'{PM}{n}/textures/'; fl = sorted(os.listdir(tx)); lf = [f for f in fl if ('leaves' in f or 'twigs' in f) and 'diff' in f][0]; al = [f for f in fl if 'lpha' in f.lower()]; al = tx+al[0] if al else None; tr = [f for f in fl if ('trunk' in f or n+'_diff' in f or ('fir' in n and 'branches' in f)) and 'diff' in f][0]
    A = Image.open(al).convert('L').resize((1024,1024), Image.LANCZOS) if al else None; D = Image.open(tx+lf).convert('RGB'); print(lf, al, tr)
    Tl, Ul = T[leaf], U[leaf]; g = coo_matrix((np.ones(len(Tl)*2), (np.r_[Tl[:,0],Tl[:,1]], np.r_[Tl[:,1],Tl[:,2]])), shape=(len(P),)*2); nc, lab = connected_components(g, directed=False); cl = lab[Tl[:,0]]; uc, ci = np.unique(cl, return_inverse=True); cnt = np.bincount(ci); print('cards', len(uc), 'tris/card', cnt.mean().round(1))
    rng = np.random.default_rng(3); keepn = min(len(uc), int(leaves/max(1,min(cnt.mean(),2)))); keep = np.zeros(len(uc), bool); keep[rng.choice(len(uc), keepn, replace=False)] = True; sc = min(4.6, (len(uc)/keepn)**.5*.92); V, UU, TT, c = [], [], [], 0
    order = np.argsort(ci, kind='stable'); st = np.r_[0, np.cumsum(cnt)]
    for q in np.nonzero(keep)[0]:   # each kept card becomes one enlarged quad fitted to its uv box
        f = order[st[q]:st[q+1]]; p, u = P[Tl[f]].reshape(-1,3), Ul[f].reshape(-1,2); m = p.mean(0); X = np.c_[u, np.ones(len(u))]; M, *_ = np.linalg.lstsq(X, p, rcond=None); lo, hi = u.min(0), u.max(0); q4 = np.array([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]]); v = np.c_[q4, np.ones(4)]@M; ext = np.linalg.norm(p.max(0)-p.min(0)); v = m+(v-m)*min(sc, 1.15/max(ext,1e-6))
        if np.linalg.norm(v-np.roll(v,2,0),axis=1).max() > 1.9: continue
        V.append(v); UU.append(q4); TT += [(c,c+1,c+2),(c,c+2,c+3)]; c += 4
    B = ~leaf; Tb, Ub, mb = T[B], U[B], mi[B]; nc2, lb = connected_components(coo_matrix((np.ones(len(Tb)*2), (np.r_[Tb[:,0],Tb[:,1]], np.r_[Tb[:,1],Tb[:,2]])), shape=(len(P),)*2), directed=False); ar = np.linalg.norm(np.cross(P[Tb[:,1]]-P[Tb[:,0]], P[Tb[:,2]]-P[Tb[:,0]]), axis=1); ca = np.bincount(lb[Tb[:,0]], ar, nc2); big = np.argsort(-ca)[:130]; kk = np.isin(lb[Tb[:,0]], big); Tb, Ub = Tb[kk], Ub[kk]; Bv, Bt, Bu = dec(bl, P, Tb, Ub, bark); bV, bU, bT = flat(Bv, Bt, Bu); LV = np.vstack(V); np.savez(f'{W}/env_{k}_0.npz', V=np.vstack([LV, bV]), U=np.vstack([np.vstack(UU), bU]), T=np.vstack([np.array(TT), bT+c]), L=np.r_[np.full(c, ti*2), np.full(len(bV), ti*2+1)], K=np.r_[np.ones(c), np.zeros(len(bV))]); print('near mesh', len(TT), len(bT), 'scale', round(sc,2))
    for i, (src, a) in enumerate(((lf, A), (tr, None))):
        im = np.asarray(Image.open(tx+src).convert('RGB').resize((1024,1024), Image.LANCZOS), np.float32)/255; no = Image.open(tx+src.replace('diff','nor_gl')).convert('RGB').resize((1024,1024), Image.LANCZOS)
        if a is not None: mk = np.asarray(a) > 100; im = tex.pad(im, mk)
        Image.fromarray(tex.u8(im)).save(f'{W}/flora{ti*2+i}_c.png'); r, g_, _ = no.split(); Image.merge('RGB', (r, g_, a if a is not None else Image.new('L', (1024,1024), 255))).save(f'{W}/flora{ti*2+i}_n.png')
    if NOIMP: return
    # impostor sheet from the full resolution tree
    bpy, obs = load(n); sc_ = bpy.context.scene
    for x in obs[1:]: bpy.data.objects.remove(x)
    o = obs[0]; o.location = (0,0,0); size = max(P[:,1].max(), np.abs(P[:,[0,2]]).max()*2)*1.02/s
    sc_.render.engine = 'CYCLES'; sc_.cycles.samples = 1; sc_.cycles.use_denoising = False; sc_.render.film_transparent = True; sc_.render.resolution_x = sc_.render.resolution_y = 1024; sc_.render.resolution_percentage = 100; sc_.view_settings.view_transform = 'Raw'; sc_.cycles.filter_width = .6; sc_.cycles.transparent_max_bounces = 32; sc_.render.image_settings.color_mode = 'RGBA'; sc_.render.image_settings.color_depth = '16'
    cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc_.collection.objects.link(cam); sc_.camera = cam; cam.data.type = 'ORTHO'; cam.data.ortho_scale = size; cam.data.clip_end = 1000; import math
    ALP = bpy.data.images.load(al) if al else None
    for mode in ('c','n'):
        for m in o.data.materials:
            nt = m.node_tree; im = [x for x in nt.nodes if x.type=='TEX_IMAGE'][0]; out = [x for x in nt.nodes if x.type=='OUTPUT_MATERIAL'][0]; e = nt.nodes.new('ShaderNodeEmission'); mx = nt.nodes.new('ShaderNodeMixShader'); tp = nt.nodes.new('ShaderNodeBsdfTransparent')
            if mode == 'c': im.image.colorspace_settings.name = 'Non-Color'; nt.links.new(im.outputs[0], e.inputs[0])
            else:
                ge = nt.nodes.new('ShaderNodeNewGeometry'); vt = nt.nodes.new('ShaderNodeVectorTransform'); vt.vector_type = 'NORMAL'; vt.convert_from = 'WORLD'; vt.convert_to = 'CAMERA'; ma = nt.nodes.new('ShaderNodeVectorMath'); ma.operation = 'MULTIPLY_ADD'; ma.inputs[1].default_value = (.5,.5,-.5); ma.inputs[2].default_value = (.5,.5,.5); nt.links.new(ge.outputs['Normal'], vt.inputs[0]); nt.links.new(vt.outputs[0], ma.inputs[0]); nt.links.new(ma.outputs[0], e.inputs[0])
            nt.links.new(tp.outputs[0], mx.inputs[1]); nt.links.new(e.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs[0])
            if ('leaves' in m.name or 'twigs' in m.name) and ALP: ai = nt.nodes.new('ShaderNodeTexImage'); ALP.colorspace_settings.name = 'Non-Color'; ai.image = ALP; gt = nt.nodes.new('ShaderNodeMath'); gt.operation = 'GREATER_THAN'; gt.inputs[1].default_value = .4; nt.links.new(ai.outputs[0], gt.inputs[0]); nt.links.new(gt.outputs[0], mx.inputs[0])
            else: mx.inputs[0].default_value = 1
        for v in range(8):
            a = v/8*2*math.pi; cam.location = (math.sin(a)*200, -math.cos(a)*200, size/2); cam.rotation_euler = (math.pi/2, 0, a); sc_.render.filepath = f'{W}/imp_{k}_{mode}{v}.png'; bpy.ops.render.render(write_still=True)
    json.dump({'size': size*s}, open(f'{W}/imp_{k}.json','w')); print(k, 'impostors', size*s)
def pack():
    b = bytearray(); parts = {}; import glob
    for f in sorted(glob.glob(W+'/env_*.npz')):
        n, l = os.path.basename(f)[4:-4].rsplit('_', 1); d = np.load(f); V, U, T = d['V'], d['U'], d['T'].astype(int); nn = np.zeros_like(V); c = np.cross(V[T[:,1]]-V[T[:,0]], V[T[:,2]]-V[T[:,0]]); _, inv = np.unique(V.round(4), axis=0, return_inverse=True); inv = inv.ravel(); acc = np.zeros((inv.max()+1, 3)); [np.add.at(acc, inv[T[:,k]], c) for k in range(3)]; nn = acc[inv]; card = d['K'] > .5
        if card.any() and n in TREES: ce = np.array([0, V[card][:,1].mean()*.85, 0]); q = V-ce; nn = np.where(card[:,None], q/np.linalg.norm(q,axis=1,keepdims=True), nn)   # puffy canopy shading
        elif card.any(): nn = np.where(card[:,None], [0,1,0], nn)
        nn = nn/(np.linalg.norm(nn,axis=1,keepdims=True)+1e-9)
        while len(b) % 4: b.append(0)
        buf = np.zeros(len(V), dtype=[('p','<f4',3),('n','i1',4),('u','<f4',2),('l','u1',4)]); buf['p'] = V; buf['n'][:,:3] = np.round(nn*127); buf['u'] = np.stack([U[:,0], 1-U[:,1]],1); buf['l'][:,0] = d['L']; buf['l'][:,1] = d['K']; o = len(b); b.extend(buf.tobytes()); io = len(b); assert len(V) < 65536; b.extend(T.astype('<u2').tobytes()); parts.setdefault(n, []).append([o, len(V), io, len(T)*3])
    src = {6:('namaqualand_boulder_03','boulder_03'), 7:('boulder_01','boulder_01'), 8:('rock_moss_set_01','rock_moss_set_01'), 9:('shrub_03','shrub_03'), 10:('shrub_04','shrub_04'), 11:('weed_plant_02','weed_plant_02')}
    for i in range(12):
        if i < 6: c, n = Image.open(f'{W}/flora{i}_c.png'), Image.open(f'{W}/flora{i}_n.png')
        else:
            p = f'{PM}{src[i][0]}/textures/'; fl = os.listdir(p); g = lambda k: Image.open(p+[f for f in fl if k in f][0]).convert('RGB').resize((1024,1024), Image.LANCZOS); c = g('diff'); r, gg, _ = g('nor_gl').split(); a = [f for f in fl if f.startswith('Alpha')]; A = Image.open(p+a[0]).convert('L').resize((1024,1024), Image.LANCZOS) if a else Image.new('L', (1024,1024), 255); n = Image.merge('RGB', (r, gg, A))
            if a: c = Image.fromarray(tex.u8(tex.pad(np.asarray(c, np.float32)/255, np.asarray(A) > 100)))
        c.save(f'{OUT}env/f{i}_c.webp', quality=84, method=6); n.save(f'{OUT}env/f{i}_n.webp', quality=84, method=6)
    C, N = Image.new('RGB', (4096,1536)), Image.new('RGB', (4096,1536)); imp = {}
    for j, k in enumerate(TREES):
        imp[k] = json.load(open(f'{W}/imp_{k}.json'))['size']
        for v in range(8):
            c = np.asarray(Image.open(f'{W}/imp_{k}_c{v}.png').convert('RGBA').resize((512,512), Image.BOX), np.float32)/255; n = np.asarray(Image.open(f'{W}/imp_{k}_n{v}.png').convert('RGBA').resize((512,512), Image.BOX), np.float32)/255; m = c[...,3] > .3; C.paste(Image.fromarray(tex.u8(tex.pad(c[...,:3], m))), (v*512, j*512)); N.paste(Image.fromarray(tex.u8(np.dstack([tex.pad(n[...,:2], m), c[...,3]]))), (v*512, j*512))
    C.save(OUT+'env/imp_c.webp', quality=86, method=6); N.save(OUT+'env/imp_n.webp', quality=86, method=6)
    open(OUT+'env/env.bin.gz','wb').write(gzip.compress(bytes(b), 9, mtime=0)); json.dump({'parts': parts, 'imp': imp, 'trees': list(TREES), 'sky': json.load(open(W+'/sky.json')), 'ground': GROUND}, open(OUT+'env/env.json','w'), separators=(',',':')); print({k:[x[3]//3 for x in v] for k,v in parts.items()}, len(b)//1024)
def treemesh(k): NOIMP.append(1); tree(k)
NOIMP = []
if __name__ == '__main__':
    for a in sys.argv[1:]: (tree(a[5:]) if a.startswith('tree:') else treemesh(a[5:]) if a.startswith('mesh:') else globals()[a]())
