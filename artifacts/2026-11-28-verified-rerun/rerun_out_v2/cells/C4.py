# v2 ADDITION (the only change to CLAP behaviour): fix all RNGs before a CLAP cell. ClapFeatureExtractor crops >10 s audio to a random 10 s window via numpy.
import os, random, numpy as np, torch
from transformers import set_seed
SEED = int(os.environ.get('SEED', '0'))
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); set_seed(SEED)
print('SEED set to', SEED)
import os
RUN_CLAP_ENHANCED = True   # v2: C4 turned on for Prime Suspect

# ---- notebook cell 24 ----
if RUN_CLAP_ENHANCED:
    # ================================================
    # LAION-CLAP Enhanced Timeline – Distress Event #1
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
    print("Loading LAION-CLAP...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(device)
    processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    print(f"✓ Model loaded on {device}")


# ---- notebook cell 25 ----
if RUN_CLAP_ENHANCED:
    # ================================================
    # ENHANCED FORENSIC QUERIES (Optimized for CLAP)
    # ================================================

    # These prompts are optimized for CLAP's training data and semantic understanding
    # Each targets specific acoustic and semantic features CLAP excels at detecting

    text_descriptions = [
        # === EARLY PERIOD (0-40s): Background/Setup ===
        "quiet background night sounds with distant faint voices",
        "people talking normally in conversational tones",
        "two people having a conversation",
        "male voice speaking calmly",
        "female voice talking normally",
        "angry or arguing voices in conversation",
        "faint yelling or raised voices in distance",
    
        # === ESCALATION (40-60s): Distress Begins ===
        "man crying and pleading with emotional distress",
        "male voice expressing pain or begging",
        "man yelling in agony or severe pain",
        "loud male voice saying fuck you aggressively",
        "woman talking loudly or shouting",
        "loud sudden bang impact or thud sound",
        "physical impact crash or door slamming",
        "man saying fuck him up in threatening tone",
    
        # === PEAK DISTRESS (60-80s): Chaos ===
        "woman screaming and crying in terror",
        "female screaming loudly in fear",
        "woman crying then suddenly stopping",
        "two men yelling loudly at the same time",
        "man laughing while woman yells wooo wooo",
        "group of men cheering and making noise",
        "multiple males acting rowdy and shouting",
        "man yelling move for xana repeatedly",
        "male voice chanting move for xana",
        "loud male voices talking over each other",
    
        # === VERBAL CONFRONTATION (80-100s): Commands ===
        "man yelling stop stop stop urgently",
        "male voice shouting stop repeatedly",
        "people talking back and forth rapidly",
        "faint female voice in background barely audible",
        "guys yelling loudly over each other",
        "woman yelling loud and clear",
        "one deep male voice and one high male voice talking",
        "multiple men talking and yelling simultaneously",
        "intense loud arguing and confrontation",
    
        # === OVERALL ACOUSTIC CATEGORIES ===
        "human screaming in terror or extreme fear",
        "biological distress vocalization",
        "panic screaming with high pitch",
        "mechanical impact or structural bang",
        "loud chaotic group of people yelling",
        "overall chaotic distressed human voices",
        "quiet normal background or silence",
    ]

    print(f"Loaded {len(text_descriptions)} optimized forensic queries\n")
    for i, desc in enumerate(text_descriptions, 1):
        print(f"{i:2d}.{desc}")


# ---- notebook cell 26 ----
if RUN_CLAP_ENHANCED:
    # ================================================
    # UPLOAD AUDIO FILE
    # ================================================

    print("Upload the 2-minute clip (Distress Event #1 - seconds 0-120):")
    clip_name = CLAP_PS_48K  # >>> EDIT: was files.upload(); now the Prime Suspect clip

    # Load audio
    audio, sr = librosa.load(clip_name, sr=48000, mono=True)
    duration = len(audio) / sr
    print(f"\n✓ Loaded: {clip_name}")
    print(f"✓ Duration: {duration:.1f}s @ {sr}Hz")


# ---- notebook cell 27 ----
if RUN_CLAP_ENHANCED:
    # ================================================
    # CHUNKED ANALYSIS (Fine-grained temporal resolution)
    # ================================================

    # Chunk setup: 5s windows, 1s hop for precise timing
    chunk_duration = 5.0
    hop_duration = 1.0
    num_chunks = int(np.ceil((duration - chunk_duration) / hop_duration)) + 1

    print(f"Analyzing {num_chunks} chunks ({chunk_duration}s windows, {hop_duration}s hop)...")

    results = []

    for i in tqdm(range(num_chunks)):
        start_sec = i * hop_duration
        end_sec = min(start_sec + chunk_duration, duration)
    
        start_sample = int(start_sec * sr)
        end_sample = int(end_sec * sr)
        chunk_audio = audio[start_sample:end_sample]
    
        # Skip if chunk too short
        if len(chunk_audio) < 16000:
            continue
    
        # Process with CLAP
        inputs = processor(
            text=text_descriptions,
            audio=[chunk_audio],  # >>> EDIT: kwarg renamed: transformers raised "`audios` is deprecated, use `audio`" in your 103937 run
            return_tensors="pt",
            padding=True,
            sampling_rate=48000
        )
    
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
        with torch.no_grad():
            outputs = model(**inputs)
    
        # Compute cosine similarities
        audio_emb = outputs.audio_embeds / outputs.audio_embeds.norm(dim=-1, keepdim=True)
        text_emb = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        sim = (audio_emb @ text_emb.T).squeeze().cpu().numpy()
    
        results.append({
            "start_sec": start_sec,
            "end_sec": end_sec,
            "mid_sec": (start_sec + end_sec) / 2,
            "similarities": sim
        })

    print(f"\n✓ Analyzed {len(results)} chunks")


# ---- notebook cell 28 ----
if RUN_CLAP_ENHANCED:
    # ================================================
    # VISUALIZATION: Similarity Heatmap
    # ================================================

    # Prepare data
    times = [r["mid_sec"] for r in results]
    sim_matrix = np.array([r["similarities"] for r in results])

    # Create figure
    fig, ax = plt.subplots(figsize=(20, 12))

    # Heatmap
    im = ax.imshow(
        sim_matrix.T,
        aspect='auto',
        cmap='Purples',
        origin='lower',
        extent=[0, duration, 0, len(text_descriptions)],
        vmin=0,
        vmax=1
    )

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, label='Cosine Similarity')

    # Y-axis labels (shortened for readability)
    y_labels = [f"{i+1}. {d[:55]}..." if len(d) > 55 else f"{i+1}.{d}"
                for i, d in enumerate(text_descriptions)]
    ax.set_yticks(np.arange(len(text_descriptions)) + 0.5)
    ax.set_yticklabels(y_labels, fontsize=8)

    # X-axis
    ax.set_xlabel("Time in clip (seconds)", fontsize=12)
    ax.set_ylabel("Query Description", fontsize=12)

    # Title
    ax.set_title(
        f"LAION-CLAP Forensic Timeline – {clip_name}\n"
        f"{len(text_descriptions)} Semantic Queries | {len(results)} Time Windows",
        fontsize=14, fontweight='bold'
    )

    # MARK KEY EVENTS FROM YOUR TRANSCRIPT
    key_events = {
        40: ("40s", "Man crying/pleading", "red"),
        48: ("48s", "Man yells agony", "orange"),
        54: ("54s", "Says fuck you", "yellow"),
        60: ("60s", "LOUD BANG", "red"),
        62: ("62s", "Fuck him up", "orange"),
        74: ("74s", "Woman screams", "red"),
        79: ("79s", "Move for Xana", "cyan"),
        96: ("96s", "Stop stop stop", "magenta"),
        106: ("106s", "Woman yells LOUD", "red"),
        108: ("108s", "Multiple men", "lime"),
    }

    for sec, (label, desc, color) in key_events.items():
        if sec <= duration:
            ax.axvline(x=sec, color=color, linestyle='--', alpha=0.8, linewidth=2)
            ax.text(sec, len(text_descriptions) + 1, label,
                   color=color, fontsize=8, ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "laion_clap_enhanced_timeline.png"), dpi=150, bbox_inches="tight")  # >>> EDIT: path
    plt.show()

    print("\n✓ Saved:", os.path.join(OUT_DIR, "laion_clap_enhanced_timeline.png"))  # >>> EDIT: path


# ---- notebook cell 29 ----
if RUN_CLAP_ENHANCED:
    # ================================================
    # FIND TOP MATCHES AT KEY TIMESTAMPS
    # ================================================

    def get_top_matches(timestamp_sec, top_n=5):
        """Get top CLAP matches at specific timestamp."""
        # Find nearest result
        nearest_idx = np.argmin(np.abs(np.array(times) - timestamp_sec))
        sims = sim_matrix[nearest_idx]
    
        # Get top matches
        top_indices = np.argsort(sims)[::-1][:top_n]
    
        return [(text_descriptions[i], sims[i]) for i in top_indices]

    print(f"{'='*80}")
    print("TOP CLAP MATCHES AT YOUR TRANSCRIPT TIMESTAMPS")
    print(f"{'='*80}")

    for ts in sorted([40, 48, 54, 60, 62, 74, 79, 96, 106, 108]):
        if ts > duration:
            continue
    
        print(f"\n{ts}s - Your note: {key_events.get(ts, ('', 'Unknown', ''))[1]}")
        print("-" * 60)
        matches = get_top_matches(ts, top_n=5)
        for i, (desc, score) in enumerate(matches, 1):
            bar = "█" * int(score * 20)
            print(f"  {i}. {score:.3f} {bar} {desc}")


# ---- notebook cell 30 ----
if RUN_CLAP_ENHANCED:
    # ================================================
    # EXPORT RESULTS
    # ================================================

    import json

    # Create detailed report
    report = {
        "model": "laion/clap-htsat-unfused",
        "audio_file": clip_name,
        "duration_seconds": duration,
        "analysis_parameters": {
            "chunk_duration": chunk_duration,
            "hop_duration": hop_duration,
            "total_chunks": len(results),
            "num_queries": len(text_descriptions)
        },
        "queries": text_descriptions,
        "timeline_results": [
            {
                "timestamp": r["mid_sec"],
                "top_matches": [
                    {
                        "query": text_descriptions[i],
                        "similarity": float(r["similarities"][i])
                    }
                    for i in np.argsort(r["similarities"])[::-1][:5]
                ]
            }
            for r in results
        ],
        "key_events_validation": {
            str(ts): {
                "your_note": key_events[ts][1],
                "top_clap_matches": [
                    {"query": q, "similarity": float(s)}
                    for q, s in get_top_matches(ts, top_n=3)
                ]
            }
            for ts in [40, 48, 54, 60, 62, 74, 79, 96, 106, 108] if ts <= duration
        }
    }

    # Save JSON
    with open(os.path.join(OUT_DIR, "laion_clap_enhanced_results.json"), "w") as f:  # >>> EDIT: path
        json.dump(report, f, indent=2)

    print("✓ Saved: laion_clap_enhanced_results.json")

    # Summary
    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*80}")
    print(f"Audio: {clip_name}")
    print(f"Duration: {duration:.1f}s")
    print(f"Queries: {len(text_descriptions)}")
    print(f"Time windows: {len(results)}")
    print(f"\nOutput files:")
    print(f"  - laion_clap_enhanced_timeline.png")
    print(f"  - laion_clap_enhanced_results.json")
    print(f"\nDark vertical bands in heatmap = strong semantic matches")
    print(f"Compare with your transcript timestamps (colored lines)")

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
