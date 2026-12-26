"""Preview any work/*.npz parts: view.py out.png cx,cy,cz size 'dirs' part[:tint] ..."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import bl, numpy as np, bpy
from PIL import Image
W = os.environ['BB_WORK']; out, c, size, dirs = sys.argv[1:5]
bl.reset(); spread = float(os.environ.get('SPREAD', 0)); res = int(os.environ.get('RES', 512))
for i, a in enumerate(sys.argv[5:]):
    n, tint, tx = (a.split(':') + ['', ''])[:3]; d = np.load(f'{W}/{n}.npz'); tx = tx or (str(d['tex']) if 'tex' in d else n)
    ck = f'{W}/{tx}_c.png'; im = np.asarray(Image.open(ck), np.float32)/255
    t = np.array([float(x) for x in tint.split(',')]) if tint else np.array([.12,.02,.015])
    lin = ((im[...,:3]+.055)/1.055)**2.4; al = im[...,3:]; lin = lin*(1-al) + lin*t*2.2*al
    p = f'{W}/_v{i}_{os.getpid()}.png'; Image.fromarray((np.clip(1.055*lin**(1/2.4)-.055,0,1)*255).astype(np.uint8)).save(p)
    m = bl.material(n, image=p); nt = m.node_tree; b = nt.nodes['Principled BSDF']
    ni = np.asarray(Image.open(f'{W}/{tx}_n.png'), np.float32)/255; xy = ni[...,:2]*2-1; zz = np.sqrt(np.clip(1-(xy**2).sum(-1),0,1))
    q = p.replace('_v','_w'); Image.fromarray((np.dstack([ni[...,:2], zz*.5+.5])*255).astype(np.uint8)).save(q)
    r = p.replace('_v','_r'); Image.fromarray((np.dstack([ni[...,2], ni[...,3], ni[...,3]*0])*255).astype(np.uint8)).save(r)
    a1 = nt.nodes.new('ShaderNodeTexImage'); a1.image = bpy.data.images.load(q); a1.image.colorspace_settings.name = 'Non-Color'; nn = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(a1.outputs[0], nn.inputs['Color']); nt.links.new(nn.outputs[0], b.inputs['Normal'])
    a2 = nt.nodes.new('ShaderNodeTexImage'); a2.image = bpy.data.images.load(r); a2.image.colorspace_settings.name = 'Non-Color'; se = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(a2.outputs[0], se.inputs[0]); nt.links.new(se.outputs[0], b.inputs['Roughness']); nt.links.new(se.outputs[1], b.inputs['Metallic'])
    V = d['V'] + ([spread*(i-(len(sys.argv)-6)/2), 0, 0] if spread else 0); T = d['T']; bl.mesh(n, V, T, d['U'], T, m)
bl.preview(out, [float(x) for x in c.split(',')], float(size), [[float(x) for x in s.split(',')] for s in dirs.split(';')], res=res)
