"""Script 19. Can flow concentration from the street network alone screen a neighbourhood?"""
# can flow concentration from the street network alone (no microclimate) screen a neighbourhood?
import json, sys, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'src'))
from heatgraph.exposure_setup import segment_flows
from heatgraph.realscene import load_scene, build_scene
from heatgraph.realpatch import load_patch
P = {}
for f in ('theory', 'theory_global'):
    P.update(json.load(open(f'data/stage5/{f}.json'))['patches'])
x, y = [], []
for pid, v in P.items():
    s = build_scene(load_patch(pid)); f = segment_flows(pid, s); L = s.segment_length_m
    w = L / L.sum(); m = (w * f).sum()
    x.append(np.sqrt((w * (f - m) ** 2).sum()) / m)
    y.append(np.mean([r['observed_share_pct'] for r in v['rows']]))
out = {'n': len(x), 'pearson_r': float(np.corrcoef(x, y)[0, 1]), 'spearman': float(spearmanr(x, y)[0]),
       'patches': dict(zip(P, map(float, x)))}
json.dump(out, open('data/stage5/network_screen.json', 'w'), indent=2)
print(out['n'], out['pearson_r'], out['spearman'])
