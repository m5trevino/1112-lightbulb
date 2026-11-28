import os
C3_CLIP = {'D2': CLAP_D2_48K, 'IMP': CLAP_IMP_44K, 'D3': CLAP_D3_44K}[os.environ['C3']]
print('C3 clip ->', C3_CLIP)
# v2 ADDITION (the only change to CLAP behaviour): fix all RNGs before a CLAP cell. ClapFeatureExtractor crops >10 s audio to a random 10 s window via numpy.
import os, random, numpy as np, torch
from transformers import set_seed
SEED = int(os.environ.get('SEED', '0'))
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); set_seed(SEED)
print('SEED set to', SEED)
# ================================================
# LAION-CLAP Chunked Heatmap – Your Final Working Version
# ================================================

# (pip install moved to the setup cell)  # >>> EDIT: removed

import torch
from transformers import ClapModel, ClapProcessor
import librosa
import numpy as np
import matplotlib.pyplot as plt
# from google.colab import files  # >>> EDIT: removed
from tqdm import tqdm

model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to("cuda" if torch.cuda.is_available() else "cpu")
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")

text_descriptions = [
    "loud male voice saying no or stop urgently early in the clip",
    "fast conflicted talking with faint female yelling crying or pleading in background",
    "faint muffled female screaming or distress cries",
    "males talking getting progressively louder and more aggressive",
    "possible male pleading or pain yelling",
    "sporadic loud yelling or talking bursts",
    "very loud triple bang or impact sound around 43 seconds",
    "loud muffled sound or thud with unclear angry or scared voices in background",
    "continuous nonstop loud yelling and screaming from multiple people",
    "one male yelling deeply while others try to cover or overpower his voice",
    "urgent male voice repeatedly saying stop stop stop",
    "faint female crying or yelling overpowered by loud excited males",
    "male yelling spikes with increasing loudness",
    "female vocal spikes or short cries",
    "loud indistinct sounds or spikes",
    "intense loud arguing or confrontation",
    "loud male spike possibly yelling",
    "loud males talking with female screaming crying in the background",
    "ending with male voices talking and yelling",
    "overall chaotic multi-person distress yelling screaming and impacts",
    "normal quiet or low-level background night sounds",
]

print("Queries loaded")

uploaded = {C3_CLIP: None}  # >>> EDIT: was files.upload(); v2: clip chosen by C3_CLIP (D2 = original; IMP, D3 = NEW runs)
clip_name = list(uploaded.keys())[0]

audio, sr = librosa.load(clip_name, sr=48000, mono=True)
duration = len(audio) / sr
print(f"Duration: {duration:.1f}s")

chunk_duration = 15.0
overlap = 5.0
hop = chunk_duration - overlap
num_chunks = int(np.ceil((duration - chunk_duration) / hop)) + 1

results = []

for i in tqdm(range(num_chunks)):
    start_sec = i * hop
    end_sec = min(start_sec + chunk_duration, duration)
    start_sample = int(start_sec * sr)
    end_sample = int(end_sec * sr)
    chunk_audio = audio[start_sample:end_sample]

    if len(chunk_audio) < 16000:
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

times = [r["mid_sec"] for r in results]
sim_matrix = np.array([r["similarities"] for r in results])
plt.figure(figsize=(16, 10))
plt.imshow(sim_matrix.T, aspect='auto', cmap='Purples', origin='lower',
           extent=[0, duration, 0, len(text_descriptions)])
plt.colorbar(label='Cosine Similarity')
plt.yticks(np.arange(len(text_descriptions)) + 0.5, [f"{i+1}. {d[:60]}..." for i, d in enumerate(text_descriptions)], fontsize=9)
plt.xlabel("Time in clip (seconds)")
plt.ylabel("Query Description")
plt.title(f"LAION-CLAP Similarity Over Time – {clip_name}")

# Your key lines
plt.axvline(43, color='red', ls='--', alpha=0.7, label="~43s triple bang")
plt.axvline(56, color='orange', ls='--', alpha=0.7, label="56–78s nonstop yelling")
plt.axvline(78, color='lime', ls='--', alpha=0.7, label="78–79s stop stop stop")
plt.axvline(88, color='cyan', ls='--', alpha=0.7, label="88–89s female spikes")
plt.axvline(95, color='purple', ls='--', alpha=0.7, label="95–103s intense arguing")

plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

print("Done. Dark bands at your times = strong matches.")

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
