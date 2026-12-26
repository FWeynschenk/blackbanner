"""Texture helpers: UV rasteriser, noise, normal from height, padding."""
import numpy as np
from scipy import ndimage as nd
def raster(T, A, n):
    """T: (tris,3,2) uv in 0..1 (v up). A: (tris,3,k) attributes. Returns image (n,n,k) and mask."""
    k = A.shape[2]; out = np.zeros((n, n, k), np.float32); mask = np.zeros((n, n), bool)
    P = T.copy(); P[..., 0] *= n; P[..., 1] = (1 - P[..., 1]) * n
    for p, a in zip(P, A):
        x0, y0 = np.floor(p.min(0) - 1).astype(int); x1, y1 = np.ceil(p.max(0) + 1).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, n), min(y1, n)
        if x1 <= x0 or y1 <= y0: continue
        X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        d = (p[1,1]-p[2,1])*(p[0,0]-p[2,0]) + (p[2,0]-p[1,0])*(p[0,1]-p[2,1])
        if abs(d) < 1e-9: continue
        u = ((p[1,1]-p[2,1])*(X-p[2,0]) + (p[2,0]-p[1,0])*(Y-p[2,1])) / d
        v = ((p[2,1]-p[0,1])*(X-p[2,0]) + (p[0,0]-p[2,0])*(Y-p[2,1])) / d
        w = 1 - u - v; m = (u >= -.02) & (v >= -.02) & (w >= -.02)
        if m.any():
            out[y0:y1, x0:x1][m] = (u[m, None]*a[0] + v[m, None]*a[1] + w[m, None]*a[2]); mask[y0:y1, x0:x1] |= m
    return out, mask
def pad(img, mask):
    i = nd.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return img[tuple(i)]
def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t*t*(3-2*t)
def hash3(i, j, k, s=0):
    h = (i.astype(np.int64)*374761393 + j.astype(np.int64)*668265263 + k.astype(np.int64)*2147483647 + s*1274126177) & 0xffffffff
    h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff; return ((h ^ (h >> 16)) & 0xffffff) / 0xffffff
def noise3(p, s=0):
    i = np.floor(p).astype(int); f = p - i; f = f*f*(3-2*f); r = 0
    for a in (0,1):
        for b in (0,1):
            for c in (0,1):
                r = r + hash3(i[...,0]+a, i[...,1]+b, i[...,2]+c, s) * np.where(a, f[...,0], 1-f[...,0]) * np.where(b, f[...,1], 1-f[...,1]) * np.where(c, f[...,2], 1-f[...,2])
    return r
def fbm3(p, o=4, s=0):
    r = 0; a = .5
    for k in range(o): r = r + a*noise3(p*2**k, s+k); a *= .5
    return r / (1 - .5**o)
def normal(h, strength=1.0, wrap=True):
    """OpenGL-style tangent normal from height (pixels)."""
    m = 'wrap' if wrap else 'nearest'
    gx = nd.sobel(h, 1, mode=m) / 8; gy = nd.sobel(h, 0, mode=m) / 8
    n = np.stack([-gx*strength, gy*strength, np.ones_like(h)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)
def u8(x): return (np.clip(x, 0, 1)*255 + .5).astype(np.uint8)
def srgb(x): x = np.clip(x, 0, 1); return np.where(x <= .0031308, x*12.92, 1.055*x**(1/2.4) - .055)
def linear(x): return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)
