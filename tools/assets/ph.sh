#!/bin/bash
# Fetch Poly Haven texture maps (CC0): ph.sh <res> <name>...   -> $BB_DL/ph/<name>_{diff,nor,arm}.jpg
mkdir -p "$BB_DL/ph"; r=$1; shift
for n in "$@"; do (
 curl -s "https://api.polyhaven.com/files/$n" -o "$BB_DL/ph/$n.json"
 python3 -I - "$BB_DL/ph/$n.json" "$r" <<'P' | while read k u; do [ -s "$BB_DL/ph/${n}_$k.jpg" ] || curl -s -o "$BB_DL/ph/${n}_$k.jpg" "$u"; done
import json,sys
j=json.load(open(sys.argv[1]));r=sys.argv[2]
for k,c in(('diff',('Diffuse','diffuse','col_01','coll1','col_1')),('nor',('nor_gl',)),('arm',('arm',)),('disp',('Displacement',))):
    for x in c:
        if x in j and r in j[x] and 'jpg' in j[x][r]: print(k,j[x][r]['jpg']['url']);break
P
) & done; wait
