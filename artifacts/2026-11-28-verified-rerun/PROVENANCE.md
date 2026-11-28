# PROVENANCE: 1112_exact_rerun.ipynb

Notebook: `/workspace/1112-method/1112_exact_rerun.ipynb` (31 cells, `nbformat` validated, Colab metadata `gpuType: T4`, `accelerator: GPU`).
Nothing was run (no model, no GPU). The ffmpeg extraction logic was dry-run on the box's copies of the camera files.

How the logs are laid out, so the line numbers below make sense:
- `/workspace/1112-method/<session>/<id>.json` are the raw log files. `user_text` is a chunk of the pasted conversation; `assistant_text` is the reply to a short message.
- `/workspace/1112-method/recon/<session>.txt` is every `user_text` chunk concatenated in order, with a `---- chunk <id> ----` marker between chunks. **Line numbers below are lines in these recon files** unless the row says `assistant_text`.
- `/workspace/1112-method/extracted/` has each source cell saved verbatim, before edits.
- Chunk boundaries in the logs strip the leading whitespace of the first line of the next chunk (the log chunker does this). I repaired that in one place (see Repairs).

Sessions: `260320-1874` is Grok web. `260320-abaea985-…` is a duplicate of it with the same content and ids `1079xx`. `260321-2030` is Kimi Code. `260622-2445` is Kimi OG; it repeats the Kimi uploads. `260321-1915` and `260601-c094ff61-…` had no cells used (failed AudioMAE / BEATs-via-unilm attempts, and a resume/summary session).

## Cell to source map

| nb cell | Section | Origin | Source file / lines |
|---|---|---|---|
| 0 | header (markdown) | NEW | n/a |
| 2 | Config | NEW | n/a (`DATA_DIR` etc.) |
| 4 | pip installs | NEW (pip lines taken from logs; see edits) | CLAP pip line: `260320-1874/103937.json` assistant_text line 6. `tensorflow-hub`: `260320-1874/103931.10.json` ("`!pip install tensorflow-hub tensorflow tensorflow-io`"). beats_trainer install is not in the logs |
| 5 | GPU check | NEW | n/a |
| 7 | ffmpeg extraction | NEW (ffmpeg flags from logs) | flags `-vn -acodec pcm_s16le -ar R -ac 1`: `260320-1874/103946.json` assistant_text (clip script); current `/home/flintx/colab/BEATs.py` |
| **9** | **A. VGGish mean-abs** | **verbatim + path edits** | `260320-1874/103932.json` `user_text` lines 2-68 (recon `260320-1874.txt` lines 1571-1640). Its output (102.72 s / 0.835, 116.16 s / 0.631, 77.76 s / 0.647) is `103933.json`; Grok's reading of it is `103934.json` |
| 11 | A2. VGGish L2 norm | verbatim + path edits | Kimi `uploads/VGGish_81b727.py`. Recon `260321-2030.txt` lines 10690-10749 (chunk `115195.2`); the same file in `260622-2445.txt` lines 24968-25025. Same code also in `260320-1874/103955.1.json` (Grok, "VGGish Script"), and the original of the L2 idea in `103931.10.json` |
| **13** | **B. BEATs (auto spikes CSV)** | **verbatim + path edits** | `260320-1874/103943.7.json` (`CODE BLOCK (python):`, recon line 3631 to the end of chunk) + `103943.8.json` (continuation, recon from line 3714). Identical duplicate: `260320-abaea985…/107903.7/.8`. Run output: CSV pasted in `103944.1.json` |
| 15 | B2. BEATs (`BEATs_011f5b.py`) | verbatim + path edits | Kimi `uploads/BEATs_011f5b.py`. Recon `260321-2030.txt` lines 10468-10575 (chunk `115195.1`); `260622-2445.txt` lines 24752-24857. Same code also in `260320-1874/103955.1.json` ("BEATs Script"). **This is the code your current `/home/flintx/colab/BEATs.py` descends from** |
| **17** | **C. CLAP whole clip, D1 queries** | **verbatim + path edits** | `260320-1874/103937.json` `assistant_text` lines 6-124 (the "FIXED" script). Output (0.3530 weird loud sound): `103938.json` `user_text` |
| 19 | C2. CLAP chunked 15 s/5 s, D1 queries | verbatim + path edits | `260320-1874/103938.json` `assistant_text` lines 42-139. Its printed queries are in `103939.json` `user_text` |
| **21** | **C3. CLAP chunked, 21 queries** | **verbatim + path edits** | Kimi `uploads/LAION-CLAP_2c4e20.py`. Recon `260321-2030.txt` lines 10578-10687 (chunks `115195.1`/`.2`); `260622-2445.txt` lines 24859-24966. Same code and 21 queries in `260320-1874/103941.2/.3.json` (what you pasted) and `103955.2/.3.json`. Run on Distress #2: `103942.json` |
| 23-30 | C4. CLAP "enhanced" (optional, off) | verbatim + path/kwarg edits | `CLAP_Enhanced_Timeline_Analysis.ipynb` written by Kimi, session `260321-2030`, ids `115164.5` to `115164.7` (recon around lines 3515-3521). Your results file `laion_clap_enhanced_results_0a428f.json` is at recon `260321-2030.txt` line 4459 |

## Which session each model came from
- **VGGish (A):** Grok web `260320-1874`, set 9 (the cell that reproduced your original peaks). **(A2):** same session's set 32 / the file you uploaded to Kimi `260321-2030`.
- **BEATs (B, B2):** Grok web `260320-1874`, sets 20 and 32 (and the Kimi upload of the same file). Uses `beats_trainer.BEATsFeatureExtractor`, never a local `BEATs.py` model class. `/home/flintx/colab/BEATs.py` is a script (B2 plus ffmpeg and `drive.mount`), not a model definition.
- **CLAP (C, C2, C3):** Grok web `260320-1874`, sets 14, 15, 19, 32 and the Kimi upload; **C4:** Kimi Code `260321-2030`.

## Every edit to your code (inputs/outputs only unless stated)

Marked in the notebook with `# >>> EDIT`. Machine-readable list: `/workspace/1112-method/edits.json`.

| cell | edit |
|---|---|
| A, A2, C, C2, C3, C4.1 | `from google.colab import files` commented out (not available on a local runtime). |
| A, A2 | `uploaded = files.upload()` became `uploaded = {p: None for p in INPUT_16K}` (same variable, so the loop `for clip_path in uploaded.keys()` is unchanged). |
| A, A2 | PNG output path: `base_name` now under `OUT_DIR/vggish_meanabs` or `OUT_DIR/vggish_l2` (was the working dir). |
| B | `file_paths` list of five `/content/*_2MIN.wav` paths became `list(INPUT_16K)`. File order differs from the original list. CSV path `/content/beats_auto_spikes.csv` became `OUT_DIR/beats_auto_spikes.csv`. |
| B2 | Same `file_paths` change; PNG path and CSV path moved into `OUT_DIR` (`beats_full_spikes.csv`). |
| C, C2, C3 | `!pip install -q …` line removed (moved to the setup cell, same package list). `files.upload()` became a fixed 48 kHz clip path (`CLAP_D1_48K` for C and C2, `CLAP_D2_48K` for C3). |
| C4 | Same pip/upload removals (clip = Prime Suspect, `CLAP_PS_48K`); output PNG/JSON paths into `OUT_DIR`. Every C4 cell is wrapped in `if RUN_CLAP_ENHANCED:` (default `False`). |
| **C4 (not a path edit)** | `processor(text=…, audios=[chunk_audio], …)` became `audio=[chunk_audio]`. Reason: your own run of the earlier script raised `ValueError: You passed keyword argument 'audios' which is deprecated. Please use 'audio' instead.` (`103937.json`). Same data, same call, only the keyword name. |
| none | Models, metrics, thresholds (`mean + 1.8*std`), chunk length/overlap (15 s / 5 s; 5 s / 1 s in C4), 21/11/9/41 query lists, embeddings, plots, normalisation: **not touched**. |

NEW cells (not from your logs): config, pip installs, GPU check (`REQUIRE_GPU`; raises if CUDA is not visible, no model is run), and ffmpeg extraction. Details:
- `pip` lines: `transformers torch torchaudio librosa matplotlib numpy tqdm` came from the CLAP cells; `tensorflow-hub` for VGGish; `pandas scipy` added because cells import them; **`git+https://github.com/ninanor/beats_trainer.git` is my addition** (the logs only show `from beats_trainer import BEATsFeatureExtractor`; an assistant suggested `Bencr/beats-trainer.git` in `103943.4`, which is not the package's repo; the real one is NINAnor/beats_trainer and it auto-downloads `BEATs_iter3_plus_AS2M.pt`).
- ffmpeg: full files to 16 kHz and 48 kHz mono PCM; five 120 s clips cut at the same windows as the earlier re-analysis (the extracted 16 kHz clips correlate r = 1.000 with `/workspace/1112-reanalysis/clips/*_2MIN.wav`).

## Repairs of the log text (not edits to your logic)
- Cell B: the log chunk `103943.8` starts at `# Peak` with its 8 leading spaces stripped. I put them back (it sits inside the `try:` inside the `for` loop). Checked by `ast.parse`.

## Gaps and ambiguities in the logs
1. **Two VGGish metrics exist.**
   - A (`mean(|embedding|)`, `librosa.load(sr=16000)`) is the code that printed 0.835 / 0.631 / 0.647 and the exact peak times 102.72 s / 116.16 s / 77.76 s (`103933.json`).
   - A2 (`np.linalg.norm`, `scipy.io.wavfile`) is the file you uploaded to Kimi, and the one published in the site's scripts page (`scripts.astro`, session `260321-2030`, `115195.4`). It gives different values. The site's script excerpt even shows only a stub of A2.
   - The site numbers match A, not A2. The earlier re-analysis used the official L2 norm of the embedding, which is A2's metric. That may be why it did not reproduce your numbers. Run both.
2. **BEATs:** several earlier failing versions are in the log (`extractor(...)` not callable, `.extract` missing, a fallback to the official unilm repo that did not work). Only B and B2 are the working ones, and both use `extractor.model.extract_features(waveform)` without a padding mask. The `beats_trainer` install command is not in any log. The checkpoint was shown loaded from `checkpoints/BEATs_iter3_plus_AS2M.pt`.
3. **CLAP query lists are per clip.** 11 queries (D1, whole clip, C), 9 queries (D1, chunked, C2), 21 queries (D2, chunked, C3), 41 queries (Prime Suspect, 5 s/1 s, C4). The logs have **no query list for Impact or Distress #3**; C4 is the only run on Prime Suspect. C and C2 are tied to the Distress #1 clip, and C3 to Distress #2 (clip choices are set by `CLAP_D1_48K` etc.).
4. **The original `*_2MIN.wav` files are not in the logs.** From the file size (10,584,078 bytes) they were 44.1 kHz mono PCM, 120 s, cut with ffmpeg. Your code resampled them in-code (librosa / torchaudio). The notebook cuts new clips from the camera mp4s at 16 kHz / 48 kHz instead. Differences from the resampler are expected to be negligible given the 8 kHz source, but I did not test that.
5. **GPU:** every cell was written for a Colab T4. VGGish runs in TensorFlow. The notebook only checks for CUDA. On `flintx` (this box) I found an Intel UHD 620, no `/dev/nvidia*`, no `nvidia-smi`, and `torch 2.13.0+cpu`. A *local* runtime on that machine would run on the CPU, so `REQUIRE_GPU` would stop it. Use hosted Colab with a T4 and the Drive folder.
6. `MODE='mp4'` (full 5-minute files, like your current `BEATs.py`): not tested, and BEATs on 300 s of audio in one pass may run out of memory on a 16 GB T4. Default is `MODE='clips'`.
7. Library versions in the original runs (transformers, torch, TF) are not in the logs, apart from Colab's Python 3.12 path and the `audio` / `audios` kwarg behaviour. The notebook installs unpinned.
