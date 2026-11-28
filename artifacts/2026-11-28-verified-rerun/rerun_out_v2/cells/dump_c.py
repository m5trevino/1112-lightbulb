# READOUT ONLY: save cell 17's printed similarities to Drive
import os, json
TAG = os.environ.get('TAG','C')
json.dump({'tag':TAG,'clip':clip_name,'seed':SEED,'scores':{d: float(s) for d, s in zip(text_descriptions, similarities)}}, open(os.path.join(OUT_DIR, f'clap_{TAG}_v2.json'),'w'), indent=1)
print('saved', TAG)
