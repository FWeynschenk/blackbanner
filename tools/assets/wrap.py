"""Last step: wrap the gzipped geometry and motion files as JSON (base64), a type every static host and the artifact viewer serves."""
import base64, json, os, sys
A = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', '..', 'assets')
for f in ('kit.bin.gz', 'anim.bin.gz', 'env/env.bin.gz'):
    p = os.path.join(A, f)
    if not os.path.exists(p): continue
    json.dump({'gz': base64.b64encode(open(p, 'rb').read()).decode()}, open(p.replace('.bin.gz', '_bin.json'), 'w')); os.remove(p)
