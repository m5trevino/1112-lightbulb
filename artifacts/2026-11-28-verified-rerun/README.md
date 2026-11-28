# 2026-11-28 verified rerun: artifacts

Everything behind the numbers on the redesigned site. Only numbers printed by this rerun appear on the site.

| File | What it is |
|---|---|
| `RUNLOG.md` | Run summary for the clean Colab T4 rerun (11:03–11:11 AM PST): inputs, edits to the original cells, environment fixes |
| `rerun_out_v2/` | Raw outputs: `logs/` (cell output), `beats_auto_spikes.csv`, `beats_full_spikes.csv`, CLAP matrices/JSON (`clap_*_v2.json`, `laion_clap_enhanced_results.json`), VGGish plots (`vggish_meanabs/`, plus `vggish_l2/` for the L2 variant), BEATs and CLAP plots, and `cells/` (the exact code that ran, incl. `v2_seed.py`) |
| `1112_exact_rerun.ipynb` | Notebook rebuilt from the original March sessions (VGGish, BEATs, CLAP cells unchanged) |
| `PROVENANCE.md` | Which original session each notebook cell came from |
| `TRACE.md` | Number-by-number trace of every claim on the old site (real / fabricated / contradicted) |
| `AUDIO_PREP.md` | How the audio went from camera file to model input (8 kHz AAC → 44.1 kHz WAV, no enhancement) |
| `CHANGES-text-fixes.md`, `CHANGES-verified.md` | Changelogs for the two redesign passes |

The same logs, plots and BEATs CSV are also served by the site under `/verified/`.

## Not included
- **The camera MP4s** (`0235.mp4`, `0240.mp4`; ~300 s each). Source recordings.
- **The five 120 s WAV cuts** (10,584,078 bytes each, ~50 MB). Recreate them with the exact command from the original March run
  (clip start = event label − 60 s):

```bash
# 0235.mp4 = nov13-2022-2.35.00.mp4 (starts 02:35:00), 0240.mp4 = nov13-2022-2.40.00.mp4 (starts 02:40:00)
ffmpeg -y -i 0235.mp4 -ss 130 -t 120 -vn -acodec pcm_s16le -ar 44100 -ac 1 Distress_Event_1_023810_2MIN.wav   # 02:37:10
ffmpeg -y -i 0240.mp4 -ss  72 -t 120 -vn -acodec pcm_s16le -ar 44100 -ac 1 Prime_Suspect_024212_2MIN.wav      # 02:41:12
ffmpeg -y -i 0240.mp4 -ss  90 -t 120 -vn -acodec pcm_s16le -ar 44100 -ac 1 Distress_Event_2_024230_2MIN.wav   # 02:41:30
ffmpeg -y -i 0240.mp4 -ss 104 -t 120 -vn -acodec pcm_s16le -ar 44100 -ac 1 Impact_Event_024244_2MIN.wav       # 02:41:44
ffmpeg -y -i 0240.mp4 -ss 118 -t 120 -vn -acodec pcm_s16le -ar 44100 -ac 1 Distress_Event_3_024258_2MIN.wav   # 02:41:58
```
Each output should be exactly 10,584,078 bytes. No filters are applied.
- Colab OAuth URLs and codes from the terminal sessions were never copied here. The shipped logs were scanned for tokens and keys and none were found (the only hit is a harmless "HF_TOKEN not set" Colab warning).
