"""Fetch Poly Haven models (gltf 1k, CC0) and HDRIs: phm.py model... / phm.py hdri:<res>:<name>"""
import sys, os, json, urllib.request, concurrent.futures as cf
D = os.environ['BB_DL']+'/phm/'
def get(u, p):
    if os.path.exists(p) and os.path.getsize(p): return
    os.makedirs(os.path.dirname(p), exist_ok=True); r = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent':'asset-fetch/1.0'}), timeout=100); open(p,'wb').write(r.read())
def one(n):
    if n.startswith('hdri:'):
        _, r, n = n.split(':'); j = json.load(urllib.request.urlopen(urllib.request.Request('https://api.polyhaven.com/files/'+n, headers={'User-Agent':'asset-fetch/1.0'}))); get(j['hdri'][r]['hdr']['url'], D+n+'.hdr'); return n, 0
    j = json.load(urllib.request.urlopen(urllib.request.Request('https://api.polyhaven.com/files/'+n, headers={'User-Agent':'asset-fetch/1.0'})))['gltf']['1k']['gltf']; tot = sum(v['size'] for v in j['include'].values())
    if tot > 420e6: return n, tot, 'SKIP'
    get(j['url'], f'{D}{n}/{n}.gltf'); [get(v['url'], f'{D}{n}/{k}') for k, v in j['include'].items()]; return n, tot//1000000
with cf.ThreadPoolExecutor(8) as ex:
    for r in ex.map(one, sys.argv[1:]): print(*r)
