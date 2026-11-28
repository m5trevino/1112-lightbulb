# v2 ADDITION (the only change to CLAP behaviour): fix all RNGs before a CLAP cell. ClapFeatureExtractor crops >10 s audio to a random 10 s window via numpy.
import os, random, numpy as np, torch
from transformers import set_seed
SEED = int(os.environ.get('SEED', '0'))
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); set_seed(SEED)
print('SEED set to', SEED)
# ================================================
# LAION-CLAP Chunked Zero-Shot – Per 15s Segment
# ================================================

# (pip install moved to the setup cell)  # >>> EDIT: removed

import torch
from transformers import ClapModel, ClapProcessor
import librosa
import numpy as np
import matplotlib.pyplot as plt
# from google.colab import files  # >>> EDIT: removed
from tqdm import tqdm

# Load model
model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to("cuda" if torch.cuda.is_available() else "cpu")
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")

text_descriptions = [
    "female spikes or short screams",
    "faint whimpering or fast yelling",
    "weird loud non-slam non-bang non-yell sound",
    "faint male voice in pain",
    "anger or arguing voices",
    "loud yelp not anger",
    "faint talking or yelling",
    "overall chaotic or distressed human voices",
    "normal quiet background or silence",
]

print("Queries:", text_descriptions)

# Upload file
uploaded = {CLAP_D1_48K: None}  # >>> EDIT: was files.upload()
clip_name = list(uploaded.keys())[0]

audio, sr = librosa.load(clip_name, sr=48000, mono=True)
duration = len(audio) / sr
print(f"Duration: {duration:.1f}s")

# Chunk parameters
chunk_duration = 15.0      # seconds per chunk
overlap = 5.0              # overlap between chunks
hop = chunk_duration - overlap
num_chunks = int(np.ceil((duration - chunk_duration) / hop)) + 1

results = []

for i in tqdm(range(num_chunks)):
    start_sec = i * hop
    end_sec = min(start_sec + chunk_duration, duration)
    start_sample = int(start_sec * sr)
    end_sample = int(end_sec * sr)
    chunk_audio = audio[start_sample:end_sample]

    if len(chunk_audio) < 16000:  # too short, skip
        continue

    inputs = processor(text=text_descriptions, audio=[chunk_audio], return_tensors="pt", padding=True, sampling_rate=48000)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    audio_emb = outputs.audio_embeds / outputs.audio_embeds.norm(dim=-1, keepdim=True)
    text_emb = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
    sim = (audio_emb @ text_emb.T).squeeze().cpu().numpy()

    results.append({
        "start_sec": start_sec,
        "end_sec": end_sec,
        "mid_sec": (start_sec + end_sec) / 2,
        "similarities": sim
    })

# Plot heatmap-style: time vs query
times = [r["mid_sec"] for r in results]
sim_matrix = np.array([r["similarities"] for r in results])

plt.figure(figsize=(14, 8))
plt.imshow(sim_matrix.T, aspect='auto', cmap='Purples', origin='lower',
           extent=[0, duration, 0, len(text_descriptions)])
plt.colorbar(label='Cosine Similarity')
plt.yticks(np.arange(len(text_descriptions)) + 0.5, text_descriptions, fontsize=9)
plt.xlabel("Time in clip (seconds)")
plt.ylabel("Query Description")
plt.title(f"LAION-CLAP Similarity Over Time – {clip_name}")
plt.axvline(48, color='orange', ls='--', alpha=0.6, label="~48s anger")
plt.axvline(60, color='red', ls='--', alpha=0.6, label="60–67s female spikes")
plt.axvline(90, color='cyan', ls='--', alpha=0.6, label="~90s male pain")
plt.axvline(109, color='lime', ls='--', alpha=0.6, label="~109s weird sound")
plt.legend()
plt.tight_layout()
plt.show()

print("Done! Look for vertical red/orange/lime spikes where your events are.")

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
