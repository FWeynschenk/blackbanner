"""Retarget Quaternius Universal Animation Library clips (CC0) to the game skeleton: assets/anim.bin.gz/json (30 fps, int16 quaternions)."""
import sys, os, json, gzip, numpy as np, glob
sys.path.insert(0, os.path.dirname(__file__))
import mh, bpy; from scipy.spatial.transform import Rotation as R
W = os.environ['BB_WORK']; OUT = os.path.join(os.path.dirname(__file__), '../../assets/'); J = np.load(W+'/body.npz')['J']; BI = mh.BI
G1 = glob.glob(mh.DL+'/ual1/**/*Godot*.glb', recursive=True)[0]; G2 = glob.glob(mh.DL+'/ual2/**/UAL2_Standard.glb', recursive=True)[0]
WANT = {G1: dict(idle='Idle_Loop', ready='Sword_Idle', walk='Walk_Loop', jog='Jog_Fwd_Loop', run='Sprint_Loop', crouch='Crouch_Fwd_Loop', death='Death01', hitc='Hit_Chest', hith='Hit_Head', jump='Jump_Start', fall='Jump_Loop', land='Jump_Land', roll='Roll', push='Push_Loop', talk='Idle_Talking_Loop'),
        G2: dict(knock='Hit_Knockback', getup='LayToIdle', shield='Idle_Shield_Loop', yes='Yes')}
clips = {}; bin_ = bytearray(); USE = mh.BONES[:19]
def conv(M): return np.array([[1,0,0],[0,0,1],[0,-1,0]])@M@np.array([[1,0,0],[0,0,-1],[0,1,0]])   # Blender Z-up -> Y-up
for glb, want in WANT.items():
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb); sc = bpy.context.scene
    arm = [o for o in sc.objects if o.type=='ARMATURE'][0]; names = [b.name for b in arm.data.bones]; low = {n.lower(): n for n in names}
    if '-v' in sys.argv: print(names)
    def f(*c):
        for x in c:
            if x in low: return low[x]
        raise KeyError(c)
    M = {'pelvis': f('pelvis','def-hips','hips'), 'spine': f('spine_01','def-spine.001'), 'chest': f('spine_03','def-spine.003'), 'neck': f('neck_01','def-neck'), 'head': f('head','def-head')}
    for S, s in (('L','l'),('R','r')):
        M['clav'+S] = f('clavicle_'+s,'def-shoulder.'+s); M['uarm'+S] = f('upperarm_'+s,'def-upper_arm.'+s); M['farm'+S] = f('lowerarm_'+s,'def-forearm.'+s); M['hand'+S] = f('hand_'+s,'def-hand.'+s); M['thigh'+S] = f('thigh_'+s,'def-thigh.'+s); M['calf'+S] = f('calf_'+s,'def-shin.'+s); M['foot'+S] = f('foot_'+s,'def-foot.'+s)
    def sample(act, fr):
        arm.animation_data.action = act
        if getattr(act, 'slots', None): arm.animation_data.action_slot = act.slots[0]
        sc.frame_set(int(np.floor(fr)), subframe=float(fr % 1)); return {b: conv(np.array((arm.matrix_world@arm.pose.bones[n].matrix).normalized().to_3x3())) for b, n in M.items()}, {b: np.array((arm.matrix_world@arm.pose.bones[n].matrix).translation)[[0,2,1]]*[1,1,-1] for b, n in M.items()}
    if not arm.animation_data: arm.animation_data_create()
    for t in arm.animation_data.nla_tracks: t.mute = True
    acts = {a.name.split('|')[-1]: a for a in bpy.data.actions}
    T = [a for n, a in acts.items() if 'TPose' in n][0]; r0, p0 = sample(T, T.frame_range[0])
    def face(p): l = p['thighL']-p['thighR']; l /= np.linalg.norm(l); return l
    print('left axis', np.round(face(p0),2), 'hip h', p0['thighL'][1].round(3)); yaw = R.identity() if face(p0)[0] > .5 else R.from_euler('y', 180, degrees=True)
    # rest alignment: my rest limb direction -> source rest limb direction
    CH = {'uarm':'farm','farm':'hand','thigh':'calf','calf':'foot'}; AL = {b: np.eye(3) for b in USE}
    for S in 'LR':
        for a, b in CH.items():
            d1 = J[BI[b+S]]-J[BI[a+S]]; d2 = yaw.apply(p0[b+S]-p0[a+S]); AL[a+S] = R.align_vectors([d2/np.linalg.norm(d2)],[d1/np.linalg.norm(d1)])[0].as_matrix()
        AL['hand'+S] = AL['farm'+S]; AL['foot'+S] = np.eye(3)
    hipS = p0['thighL'][1]; hipM = J[BI['thighL']][1]; k = hipM/hipS; Y = yaw.as_matrix()
    for name, src in want.items():
        a = acts[src]; f0, f1 = a.frame_range; fps = sc.render.fps; n = max(2, int(round((f1-f0)/fps*30))+1); Q = np.zeros((n, len(USE), 4)); P = np.zeros((n, 3))
        for i in range(n):
            r, p = sample(a, f0+(f1-f0)*i/(n-1))
            for j, b in enumerate(USE): Q[i,j] = R.from_matrix(Y@r[b]@r0[b].T@Y.T@AL[b]).as_quat()
            P[i] = yaw.apply(p['pelvis']-p0['pelvis'])*k
        for i in range(1, n): s = (Q[i]*Q[i-1]).sum(-1) < 0; Q[i][s] *= -1
        loop = src.endswith('Loop') or src == 'Sword_Idle'; o = len(bin_); bin_.extend(np.round(Q*32767).astype('<i2').tobytes()); bin_.extend(np.round(P*8000).clip(-32767,32767).astype('<i2').tobytes()); foot = []
        clips[name] = {'o': o, 'n': n, 'loop': bool(loop), 'len': round((n-1)/30, 3)}
json.dump({'bones': USE, 'clips': clips}, open(OUT+'anim.json','w'), separators=(',',':')); open(OUT+'anim.bin.gz','wb').write(gzip.compress(bytes(bin_), 9, mtime=0)); print({k: (v['n'], v['len']) for k, v in clips.items()}, len(bin_)//1024, 'KB')
