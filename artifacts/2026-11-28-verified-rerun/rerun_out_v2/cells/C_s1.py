# v2 ADDITION (the only change to CLAP behaviour): fix all RNGs before a CLAP cell. ClapFeatureExtractor crops >10 s audio to a random 10 s window via numpy.
import os, random, numpy as np, torch
from transformers import set_seed
SEED = int(os.environ.get('SEED', '0'))
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); set_seed(SEED)
print('SEED set to', SEED)
# ================================================
# FIXED LAION-CLAP Zero-Shot Analysis – Customized for Matthew's 0–120s Timeline Notes
# ================================================

# (pip install moved to the setup cell)  # >>> EDIT: removed

import torch
from transformers import ClapModel, ClapProcessor
import librosa
import numpy as np
import matplotlib.pyplot as plt
# from google.colab import files  # >>> EDIT: removed
from tqdm import tqdm

# Load model & processor
print("Loading LAION-CLAP (htsat-unfused)...")
model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to("cuda" if torch.cuda.is_available() else "cpu")
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")

# Your timeline events as descriptive queries
text_descriptions = [
    "people talking normally for the first 20 seconds",
    "anger or arguing voices around 48 seconds",
    "female spikes or short screams at 60 to 67 seconds",
    "faint voices getting faster, possibly arguing through 84 seconds",
    "faint male voice in pain around 90 seconds",
    "loud yelp sound at 92 to 94 seconds, not anger",
    "faint whimpering and fast yelling or whimper spikes at 96 to 98 seconds",
    "weird loud non-slam non-bang non-yell sound at 109 seconds",
    "faint talking or yelling from 110 to 120 seconds",
    "overall chaotic or distressed human voices",
    "normal quiet background night sounds or silence",
]

print("Timeline-based queries loaded:")
for i, desc in enumerate(text_descriptions, 1):
    print(f"{i:2d}. {desc}")

# ────────────────────────────────────────────────
# Upload your audio file
# ────────────────────────────────────────────────
print("\nUpload your audio file (WAV preferred, ~2 minutes long):")
uploaded = {CLAP_D1_48K: None}  # >>> EDIT: was files.upload(); now the Distress #1 clip from the extraction cell

if len(uploaded) == 0:
    print("No file uploaded. Run again.")
else:
    clip_name = list(uploaded.keys())[0]
    print(f"\n{'═'*70}")
    print(f"PROCESSING FILE: {clip_name}")
    print(f"{'═'*70}")

    # Load audio at 48 kHz (required by CLAP)
    audio, sr = librosa.load(clip_name, sr=48000, mono=True)
    duration = len(audio) / sr
    print(f"Audio loaded — duration: {duration:.1f} seconds")

    # Prepare inputs – use 'audio' key (fixed from 'audios')
    try:
        inputs = processor(
            text=text_descriptions,
            audio=[audio],              # <-- FIXED: 'audio' not 'audios'
            return_tensors="pt",
            padding=True,
            sampling_rate=48000
        )
    except TypeError as e:
        # Fallback for very old processor versions
        print("Warning: Falling back to older processor call style...")
        inputs = processor(
            text=text_descriptions,
            audios=[audio],
            return_tensors="pt",
            padding=True,
            sampling_rate=48000
        )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Run inference
    print("Running zero-shot inference...")
    with torch.no_grad():
        outputs = model(**inputs)

    # Normalize embeddings → cosine similarities
    audio_emb = outputs.audio_embeds / outputs.audio_embeds.norm(dim=-1, keepdim=True)
    text_emb = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
    similarities = (audio_emb @ text_emb.T).squeeze().cpu().numpy()

    # ────────────────────────────────────────────────
    # Display sorted results
    # ────────────────────────────────────────────────
    print("\nZero-Shot Similarity Scores – Higher = stronger match to your description")
    print("─"*80)
    sorted_idx = np.argsort(similarities)[::-1]
    for idx in sorted_idx:
        score = similarities[idx]
        desc = text_descriptions[idx]
        print(f"{score:>6.4f}   {desc}")

    top_desc = text_descriptions[sorted_idx[0]]
    top_score = similarities[sorted_idx[0]]
    print(f"\nTop overall match: {top_desc} ({top_score:.4f})")

    # Horizontal bar chart
    plt.figure(figsize=(14, 8))
    y_pos = np.arange(len(text_descriptions))
    plt.barh(y_pos, similarities, color='purple', alpha=0.9)
    plt.yticks(y_pos, [f"{i+1}. {d}" for i, d in enumerate(text_descriptions)], fontsize=10)
    plt.xlabel("Cosine Similarity (higher = better match)", fontsize=12)
    plt.title(f"LAION-CLAP Timeline Event Matches\n{clip_name} ({duration:.1f} seconds)", fontsize=14, pad=20)
    plt.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("\nDone! High scores on female spikes, whimpering, weird sound, arguing, etc. = strong confirmation.")
    print("If 'normal quiet background' is highest or all scores <0.20–0.25, clip is mostly ambient.")

# READOUT ONLY: save cell 17's printed similarities to Drive
import os, json
TAG = os.environ.get('TAG','C')
json.dump({'tag':TAG,'clip':clip_name,'seed':SEED,'scores':{d: float(s) for d, s in zip(text_descriptions, similarities)}}, open(os.path.join(OUT_DIR, f'clap_{TAG}_v2.json'),'w'), indent=1)
print('saved', TAG)
