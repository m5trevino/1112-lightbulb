# READOUT ONLY (no model math): save the matrices cells 19/21 already computed
import os, json, numpy as np, matplotlib.pyplot as plt
TAG = os.environ.get('TAG','x')
o = OUT_DIR
m = np.array(sim_matrix)
d = {'tag':TAG,'clip':clip_name,'times_mid_sec':[float(t) for t in times],'queries':list(text_descriptions),'sim_matrix':m.tolist()}
json.dump(d, open(os.path.join(o,f'clap_{TAG}_matrix_v2.json'),'w'), indent=1)
plt.savefig(os.path.join(o,f'clap_{TAG}_heatmap_v2.png'), dpi=100)
print('TAG',TAG,'clip',os.path.basename(clip_name),'shape',m.shape)
print('overall max', float(m.max()))
for qi,q in enumerate(text_descriptions):
    ti=int(np.argmax(m[:,qi])); print(f'  q{qi+1:02d} max {m[ti,qi]:.4f} at mid {times[ti]:.1f}s  | {q}')
flat=np.dstack(np.unravel_index(np.argsort(-m.ravel())[:5], m.shape))[0]
print('top5 cells:'); 
for ti,qi in flat: print(f'   {m[ti,qi]:.4f} t_mid={times[ti]:.1f}s  {text_descriptions[qi]}')
