"""Decimate LODs and pack every kit part into assets/kit.bin.gz + assets/kit.json; textures into assets/tex/."""
import sys, os, json, gzip, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import bl, bpy, mh; from PIL import Image; from scipy.spatial import cKDTree
W = os.environ['BB_WORK']; OUT = os.environ.get('BB_OUT') or os.path.join(os.path.dirname(__file__), '../../assets/'); os.makedirs(OUT+'tex', exist_ok=True)
bin_ = bytearray(); parts = {}; LAY = ['head0','head1','head2','head3','head4','head5','body','gear','arms','horse']
def normals(V, T, weld):
    if weld: _, inv = np.unique(np.round(V*2e4).astype(int), axis=0, return_inverse=True); inv = inv.ravel()
    else: inv = np.arange(len(V))
    n = np.zeros((inv.max()+1, 3)); c = np.cross(V[T[:,1]]-V[T[:,0]], V[T[:,2]]-V[T[:,0]])
    for k in range(3): np.add.at(n, inv[T[:,k]], c)
    n = n[inv]; return n/(np.linalg.norm(n, axis=1, keepdims=True)+1e-12)
def put(name, lod, V, U, T, Wt, layer, weld):
    a = T[:,0] != T[:,1]; T = T[a & (T[:,1] != T[:,2]) & (T[:,0] != T[:,2])]; ar = np.linalg.norm(np.cross(V[T[:,1]]-V[T[:,0]], V[T[:,2]]-V[T[:,0]]), axis=1); T = T[ar > 1e-9]
    used = np.unique(T); m = np.zeros(len(V), int); m[used] = np.arange(len(used)); V, U, Wt, T = V[used], U[used], Wt[used], m[T]; N = normals(V, T, weld); assert len(V) < 65536 and np.abs(V).max() < 4, (name, np.abs(V).max())
    idx = np.argsort(-Wt, 1)[:, :4]; w = np.take_along_axis(Wt, idx, 1); w = w/w.sum(1, keepdims=True); q = np.floor(w*255+.5).astype(int); q[:,0] += 255-q.sum(1)
    while len(bin_) % 4: bin_.append(0)
    buf = np.zeros(len(V), dtype=[('p','<i2',4),('n','i1',4),('u','<u2',2),('b','u1',4),('w','u1',4)]); buf['p'][:,:3] = np.round(V/4*32767); buf['n'][:,:3] = np.round(N*127); buf['u'] = np.round(np.clip(np.stack([U[:,0], 1-U[:,1]],1),0,1)*65535); buf['b'] = idx; buf['w'] = q
    o = len(bin_); bin_.extend(buf.tobytes()); io = len(bin_); bin_.extend(T.astype('<u2').tobytes())
    p = parts.setdefault(name, {'layer': LAY.index(layer), 'lods': []}); assert len(p['lods']) == lod; p['lods'].append([o, len(V), io, len(T)*3])
def decimate(d, target):
    V, U, T = d['V'], d['U'], d['T']; key, inv = np.unique(np.round(V*2e4).astype(int), axis=0, return_inverse=True); inv = inv.ravel(); P = np.zeros((len(key),3)); P[inv] = V; F = inv[T]; ok = (F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2]); T, F = T[ok], F[ok]
    _, ui = np.unique(np.sort(F, 1), axis=0, return_index=True); T, F = T[ui], F[ui]; bl.reset(); o = bl.mesh('m', P, F, U, T); m = o.modifiers.new('d', 'DECIMATE'); m.ratio = min(1, target/len(F)); m.use_collapse_triangulate = True; bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.modifier_apply(modifier='d')
    me = o.data; v = np.empty(len(me.vertices)*3); me.vertices.foreach_get('co', v); v = bl.y(v.reshape(-1,3)); li = np.empty(len(me.loops), int); me.loops.foreach_get('vertex_index', li); uv = np.empty(len(li)*2); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1,2)
    k, inv = np.unique(np.column_stack([li, np.round(uv*4096).astype(int)]), axis=0, return_inverse=True); inv = inv.ravel(); f = np.zeros(len(k), int); f[inv] = np.arange(len(inv)); NV = v[k[:,0]]; NU = uv[f]; w = d['W'][cKDTree(np.c_[V, U*.3]).query(np.c_[NV, NU*.3])[1]]; return NV, NU, inv.reshape(-1,3), w
J = np.load(W+'/body.npz')['J']
for n, lods in [('body', (5600,1900,720,260))]+[(f'head{i}', (4600,1300,420,120)) for i in range(6)]+[('horse', (8500,2800,950,330))]:
    d = dict(np.load(f'{W}/{n}.npz'))
    if n.startswith('head'): d['V'] = d['V']+(J[4]-d['J'][4])   # all heads share one neck joint
    for i, t in enumerate(lods): put(n, i, *decimate(d, t), n, True)
import glob
for f in sorted(glob.glob(W+'/*_l0.npz')):
    n = os.path.basename(f)[:-7]
    for i in range(3): d = np.load(f'{W}/{n}_l{i}.npz'); put(n, i, d['V'], d['U'], d['T'], d['W'], str(d['tex']), False)
H = np.load(W+'/horse.npz')['J']; sys.modules.pop('horse', None)
HP = [-1,0,0,2,3,0,5,6,0,8,9,1,11,12,13,1,15,16,17,1,19,20]
V0 = mh.curl_hands(mh.human({'macrodetails/asian-male-young':1, 'macrodetails/universal-male-young-averagemuscle-averageweight':.7, 'macrodetails/universal-male-young-maxmuscle-averageweight':.3})); grip = {}
for S in 'LR':   # hand grip frame in the rest pose: y = shaft toward the index finger, z = away from the forearm
    y = mh.joint(V0,'finger2-1.'+S)-mh.joint(V0,'finger5-1.'+S); y /= np.linalg.norm(y); f = mh.joint(V0,'finger3-1.'+S)-mh.joint(V0,'wrist.'+S); f -= y*(f@y); f /= np.linalg.norm(f); grip[S] = np.round([np.cross(y, f), y, f],5).tolist()
json.dump({'grip': grip, 'layers': LAY, 'bones': mh.BONES, 'parent': mh.PARENT, 'joints': np.round(J,5).tolist(), 'hjoints': np.round(H,5).tolist(), 'hparent': HP, 'parts': parts}, open(OUT+'kit.json','w'), separators=(',',':'))
open(OUT+'kit.bin.gz','wb').write(gzip.compress(bytes(bin_), 9, mtime=0))
for l in LAY:
    c, n = Image.open(f'{W}/{l}_c.png'), Image.open(f'{W}/{l}_n.png'); s = (1024,1024); r,g,b,a = c.split(); C = Image.merge('RGB',(r,g,b)).resize(s, Image.LANCZOS); nx,ny,ro,me = n.split(); C.save(f'{OUT}tex/{l}_c.webp', quality=88, method=6); Image.merge('RGB',(nx,ny,ro)).resize(s, Image.LANCZOS).save(f'{OUT}tex/{l}_n.webp', quality=88, method=6); Image.merge('RGB',(a,me,me)).resize((512,512), Image.LANCZOS).save(f'{OUT}tex/{l}_m.webp', quality=85, method=6)
print({k:[x[3]//3 for x in v['lods']] for k,v in parts.items() if not k.startswith('w_')}); print(len(bin_)//1024, 'KB raw')
