"""MakeHuman base mesh loader (CC0): targets, merged skin weights, fitted accessories.
Output space: metres, Y up, facing +Z, feet at y=0, x>0 is the character's left."""
import json, os, numpy as np
DL = os.environ.get('BB_DL', 'dl')
D = DL + '/mh/makehuman/data/'
SYS = DL + '/mhsys/'

BONES = ['pelvis','spine','chest','neck','head','clavL','uarmL','farmL','handL','clavR','uarmR','farmR','handR',
         'thighL','calfL','footL','thighR','calfR','footR','skirtF','skirtB','weapon','shield']
PARENT = [-1,0,1,2,3,2,5,6,7,2,9,10,11,0,13,14,0,16,17,0,0,12,8]
BI = {b: i for i, b in enumerate(BONES)}

def _load_obj(p):
    V, T, F, FT, G, g = [], [], [], [], [], ''
    for l in open(p):
        s = l.split()
        if not s: continue
        if s[0] == 'v': V.append([float(x) for x in s[1:4]])
        elif s[0] == 'vt': T.append([float(x) for x in s[1:3]])
        elif s[0] == 'g': g = s[1]
        elif s[0] == 'f':
            a = [x.split('/') for x in s[1:]]
            F.append([int(x[0]) - 1 for x in a]); FT.append([int(x[1]) - 1 if len(x) > 1 and x[1] else 0 for x in a]); G.append(g)
    return np.array(V), np.array(T), F, FT, np.array(G)

_base = None
def base():
    global _base
    if _base is None: _base = _load_obj(D + '3dobjs/base.obj')
    return _base

def human(targets):
    """targets: {relative path without .target: weight}. Returns vertices in MakeHuman units (dm)."""
    V = base()[0].copy()
    for t, w in targets.items():
        for l in open(D + 'targets/' + t + '.target'):
            if l[0] == '#' or not l.strip(): continue
            a = l.split(); V[int(a[0])] += w * np.array([float(a[1]), float(a[2]), float(a[3])])
    return V

def sym(name, w): return {name.replace('*', 'l'): w, name.replace('*', 'r'): w}

_rig = None
def rig():
    global _rig
    if _rig is None:
        s = json.load(open(D + 'rigs/default.mhskel')); w = json.load(open(D + 'rigs/default_weights.mhw'))['weights']
        _rig = (s, w)
    return _rig

def joint(V, bone, end='head'):
    s, _ = rig(); return V[s['joints'][s['bones'][bone][end]]].mean(0)

def _map(b):
    S = 'L' if b.endswith('.L') else 'R' if b.endswith('.R') else ''
    n = b.split('.')[0]
    if n in ('root', 'pelvis', 'spine05'): return 'pelvis'
    if n in ('spine04', 'spine03'): return 'spine'
    if n in ('spine02', 'spine01', 'breast'): return 'chest'
    if n.startswith('neck'): return 'neck'
    if n in ('clavicle', 'shoulder01'): return 'clav' + S
    if n.startswith('upperarm'): return 'uarm' + S
    if n.startswith('lowerarm'): return 'farm' + S
    if n == 'wrist' or n.startswith('finger') or n.startswith('metacarpal'): return 'hand' + S
    if n.startswith('upperleg'): return 'thigh' + S
    if n.startswith('lowerleg'): return 'calf' + S
    if n == 'foot' or n.startswith('toe'): return 'foot' + S
    return 'head'

def weights(n):
    W = np.zeros((n, len(BONES)))
    for b, l in rig()[1].items():
        i = BI[_map(b)]
        for v, w in l: W[v, i] += w
    s = W.sum(1, keepdims=True); s[s == 0] = 1
    return W / s

def joints(V):
    J = {'pelvis': (joint(V,'upperleg01.L') + joint(V,'upperleg01.R')) / 2 + [0, .35, 0], 'spine': joint(V,'spine04'), 'chest': joint(V,'spine02'),
         'neck': joint(V,'neck01'), 'head': joint(V,'head')}
    for S in 'LR':
        J['clav'+S] = joint(V,'clavicle.'+S); J['uarm'+S] = joint(V,'upperarm01.'+S); J['farm'+S] = joint(V,'lowerarm01.'+S); J['hand'+S] = joint(V,'wrist.'+S)
        J['thigh'+S] = joint(V,'upperleg01.'+S); J['calf'+S] = joint(V,'lowerleg01.'+S); J['foot'+S] = joint(V,'foot.'+S)
    p = J['pelvis']
    J['skirtF'] = p + [0, .2, .9]; J['skirtB'] = p + [0, .2, -.9]
    for S, n in (('R','weapon'), ('L','shield')):
        J[n] = (joint(V,'finger2-1.'+S) + joint(V,'finger5-1.'+S)) / 2
    return np.array([J[b] for b in BONES])

def rot(axis, a):
    x, y, z = axis / np.linalg.norm(axis); c, s = np.cos(a), np.sin(a); C = 1 - c
    return np.array([[c+x*x*C, x*y*C-z*s, x*z*C+y*s], [y*x*C+z*s, c+y*y*C, y*z*C-x*s], [z*x*C-y*s, z*y*C+x*s, c+z*z*C]])

def curl_hands(V, amount=1.0):
    """Close both hands into a grip by posing the finger bones. The right side is computed as a mirrored left."""
    V = V.copy(); w = rig()[1]; m = np.array([-1, 1, 1])
    for S in 'LR':
        q = (lambda p: p * m) if S == 'R' else (lambda p: p)
        jw, k2, k5 = q(joint(V,'wrist.'+S)), q(joint(V,'finger2-1.'+S)), q(joint(V,'finger5-1.'+S))
        for f in range(1, 6):
            chain = [f'finger{f}-{i}.{S}' for i in (1, 2, 3)]
            P = [q(joint(V, b)) for b in chain] + [q(joint(V, chain[2], 'tail'))]
            ax = (k5 - k2) / np.linalg.norm(k5 - k2)
            ang = [1.15, 1.35, .8] if f > 1 else [.3, .55, .7]
            if f == 1:
                d = P[1] - P[0]; palm = np.cross(k5 - k2, jw - (k2 + k5) / 2); palm /= np.linalg.norm(palm)
                ax = np.cross(d / np.linalg.norm(d), ax + palm * .9); ax /= np.linalg.norm(ax)
            R = np.eye(3); o = P[0].copy(); disp = np.zeros_like(V)
            for i, b in enumerate(chain):
                R = rot(ax, ang[i] * amount) @ R
                for v, ww in w.get(b, []): disp[v] += ww * q(o + R @ (q(V[v]) - P[i]) - q(V[v]))
                o = o + R @ (P[i+1] - P[i])
            V += disp
    return V

def scale(V, J=None):
    y0 = V[:13380, 1].min()
    f = lambda A: (A - [0, y0, 0]) * .1
    return f(V) if J is None else (f(V), f(J))

def fit_clo(V, path):
    """Load a .mhclo accessory fitted on morphed vertices V (dm). Returns verts, uvs, faces, face uvs."""
    d = os.path.dirname(path); obj = None; refs = []; sc = [None]*3; on = False
    for l in open(path, errors='ignore'):
        a = l.split()
        if not a: continue
        if a[0] == 'obj_file': obj = a[1]
        elif a[0] in ('x_scale', 'y_scale', 'z_scale'): sc['xyz'.index(a[0][0])] = (int(a[1]), int(a[2]), float(a[3]))
        elif a[0] == 'verts': on = True
        elif on:
            if a[0].lstrip('-').isdigit(): refs.append([float(x) for x in a])
            else: on = False
    _, T, F, FT, _ = _load_obj(d + '/' + obj)
    S = np.array([abs(V[s[0]][i] - V[s[1]][i]) / s[2] if s else 1 for i, s in enumerate(sc)])
    out = []
    for r in refs:
        if len(r) == 1: out.append(V[int(r[0])])
        else: out.append(V[int(r[0])]*r[3] + V[int(r[1])]*r[4] + V[int(r[2])]*r[5] + np.array(r[6:9])*S)
    return np.array(out), T, F, FT
