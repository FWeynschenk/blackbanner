"""Small Blender helpers. Meshes are handled Y-up in numpy and converted at the border."""
import bpy, numpy as np, math
from mathutils import Vector
def reset(): bpy.ops.wm.read_factory_settings(use_empty=True)
def z(V): V = np.asarray(V, float); return np.stack([V[:,0], -V[:,2], V[:,1]], 1)
def y(V): V = np.asarray(V, float); return np.stack([V[:,0], V[:,2], -V[:,1]], 1)
def mesh(name, V, F, T=None, FT=None, mat=None, smooth=True):
    m = bpy.data.meshes.new(name); m.from_pydata(z(V).tolist(), [], [list(map(int, f)) for f in F]); 
    if T is not None:
        u = m.uv_layers.new(name='uv'); u.data.foreach_set('uv', np.array([T[i] for f in FT for i in f], np.float32).ravel())
    m.validate(); m.update()
    o = bpy.data.objects.new(name, m); bpy.context.scene.collection.objects.link(o)
    if smooth: m.polygons.foreach_set('use_smooth', [True]*len(m.polygons))
    if mat: m.materials.append(mat)
    return o
def material(name, color=(.5,.5,.5), rough=.7, metal=0, image=None, alpha=False, normal=None, colorspace='sRGB'):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal
    if image:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(image, check_existing=True) if isinstance(image, str) else image
        nt.links.new(t.outputs[0], b.inputs['Base Color'])
        if alpha: nt.links.new(t.outputs[1], b.inputs['Alpha'])
    return m
def preview(out, center, size, dirs=((.4,.1,1),), res=512, samples=16, hdri=None):
    s = bpy.context.scene; c = Vector(z([center])[0]); outs = []
    if not s.world:
        w = bpy.data.worlds.new('w'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.75,.82,.95,1); w.node_tree.nodes['Background'].inputs[1].default_value = .6; s.world = w
        l = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); l.data.energy = 3.5; l.data.angle = .02; l.rotation_euler = (.9, .15, .7); s.collection.objects.link(l)
    s.render.engine = 'CYCLES'; s.cycles.samples = samples; s.cycles.use_denoising = False; s.render.resolution_x = s.render.resolution_y = res; s.render.resolution_percentage = 100
    s.view_settings.view_transform = 'AgX'
    from PIL import Image
    for i, d in enumerate(dirs):
        cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); s.collection.objects.link(cam); s.camera = cam; cam.data.lens = 85
        dv = Vector(z([d])[0]).normalized(); cam.location = c + dv * size * 2.6; cam.rotation_euler = (-dv).to_track_quat('-Z', 'Y').to_euler(); cam.data.clip_start = .01
        p = f'{out}.{i}.png'; s.render.filepath = p; bpy.ops.render.render(write_still=True); outs.append(p); bpy.data.objects.remove(cam)
    im = Image.new('RGB', (res*len(outs), res))
    for i, p in enumerate(outs): im.paste(Image.open(p).convert('RGB'), (res*i, 0))
    im.save(out)
