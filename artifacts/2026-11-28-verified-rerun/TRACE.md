# 1112-lightbulb: number-by-number provenance trace

Prepared 2026-11-28 (PT). Read-only work: Search Monkey's vault (`/media/storage/graphdb/session_site/vault.db`, FTS `chat_text_fts`), the session logs already extracted in `/workspace/1112-method/`, the site repo (fresh read-only clone at `/workspace/1112-trace/repo`, 19 commits, 2026-03-21 to 03-23), and our T4 rerun (`/workspace/1112-rerun-colab/rerun_out/`). Nothing was pushed, deployed or changed in the site.

How to read the refs: `session / chatset` = the Search Monkey session id and chat-set id. Line numbers point into the per-session text dumps in `/workspace/1112-trace/dump/` and `/workspace/1112-trace/vault/`.
**Vault dates are ingest dates, not when the chat happened.** The Kimi-OG session `260622-2445` is dated 2026-06-22 in the vault, but its content is from mid-March 2026: it built the site the repo committed on 2026-03-21.

Verdict key:
- **REAL**: printed by code. The output line is quoted.
- **REAL-ROUNDED**: real output, but the site shows it rounded or reworded.
- **SCREENSHOT**: the number appears only as an LLM reading a plot image the user uploaded. The image is not in the logs, so it is plausible but can't be checked from text.
- **UNVERIFIABLE**: produced by a script whose output isn't in any log.
- **CONTRADICTED**: a real printed output gives a different number.
- **FABRICATED**: typed by an LLM into site code or JSON with no supporting output. In some cases a real value was copied from a different clip or model.

## 0. Who did what (the sessions)

| Session (vault id) | Tool / LLM | Real date (from content) | Role |
|---|---|---|---|
| `260306-1657`, `260308-1669` (Grok web), `260307 birdie.evidence.audio.clips` (AI Studio) | Grok / Gemini | early Mar 2026 | First "birdie portal": process_2am scan of the 2 AM mp4s, RED/YELLOW tagging, BRICK/MESS/SHRED/SHRIEK images |
| (pasted inside `260622-2445`, lines ~6500-6700; "Planner Response", `cci:` links) | Windsurf/Antigravity agent, model unknown | ~Mar 19 2026 | `extract_all.py` (20 s clips), `batch_analysis.py`, `targeted_analysis.py` (roughness/crest/flatness), `roughness_0227.py`, `run_ai_clip.py` (Wav2Vec2) |
| `260320 master.document.ready.for.you` (AI Studio) | Gemini persona | Mar 20 | Describes `tag_forsures.py` as "the script that **injects the 'Expert Analysis' write-ups**" (chatset 32002) |
| `260622-2445` | **Kimi-OG** | ~Mar 19-21 | Rebuilt findings.json with hard-coded FOR_SURE data. Made the five `*_2MIN.wav` clips. User ran VGGish (Colab) and sent screenshots. Wrote timeline markers. Same Kimi sessions as `/home/flintx/.kimi/sessions/.../e68e58f7…` |
| `260320-1874` (dup `260320-abaea985…`) | **Grok web** | Mar 20 | Batch VGGish run (printed), LAION-CLAP runs, BEATs runs (CSV) |
| `260321-2030` | **Kimi Code** | Mar 21 | Built the Astro "triangulation" site. **Hard-coded the BEATs/CLAP/convergence table.** Repo initial commit 679d549 = 2026-03-21 02:56 -0700 |
| `260321-1915`, `260622-2288` (dup) | Kimi Code | Mar 21 | AudioMAE attempts. Nothing used on the site |

## 1. The original 2-minute clips (needed to align our rerun)

Source: Kimi-OG `260622-2445`, chatsets 119490-119495 (dump lines ~15620-16360). The first script used `-ss 02:37:10` and produced empty files (ffmpeg printed `Output file is empty, nothing was encoded`). The fixed script that was run used offsets in seconds:

```
EVENTS = [
    ("nov13-2022-2.35.00.mp4", 130, "Distress_Event_1_023810"),   # 2:37:10
    ("nov13-2022-2.40.00.mp4", 72, "Prime_Suspect_024212"),       # 2:41:12
    ("nov13-2022-2.40.00.mp4", 90, "Distress_Event_2_024230"),    # 2:41:30
    ("nov13-2022-2.40.00.mp4", 104, "Impact_Event_024244"),       # 2:41:44
    ("nov13-2022-2.40.00.mp4", 118, "Distress_Event_3_024258"),   # 2:41:58
]
cmd = ['ffmpeg', '-y', '-i', src, '-ss', str(start_sec), '-t', '120',
       '-vn', '-acodec', 'pcm_s16le', '-ar', '44100', '-ac', '1', out_path]
```
Rule: start = event label − 60 s, 120 s long, 44.1 kHz mono s16.

| Clip | Source mp4 (= his file) | Start offset in mp4 | Clock window (file start + offset) | Our T4 rerun used | Difference |
|---|---|---|---|---|---|
| Distress_Event_1_023810 | 0235.mp4 | **130 s** | 02:37:10–02:39:10 | 155.0 s | +25 s |
| Prime_Suspect_024212 | 0240.mp4 | **72 s** | 02:41:12–02:43:12 | 77.0 s | +5 s |
| Distress_Event_2_024230 | 0240.mp4 | **90 s** | 02:41:30–02:43:30 | 91.0 s | +1 s |
| Impact_Event_024244 | 0240.mp4 | **104 s** | 02:41:44–02:43:44 | 102.0 s | −2 s |
| Distress_Event_3_024258 | 0240.mp4 | **118 s** | 02:41:58–02:43:58 | 120.5 s | +2.5 s |

Checks I ran:
- The log's ffprobe shows `nov13-2022-2.35.00.mp4` = 00:05:00.00 at 1985 kb/s and `2.40.00.mp4` = 00:04:59.39 at 2143 kb/s. His `~/Downloads/1112-src/0235.mp4` is 300.000 s at 1985950 b/s, and `0240.mp4` is 299.392 s at 2143781 b/s. **They are the same files.**
- I re-cut the five clips with the exact command above (his ffmpeg 5.1.9). Each file is **10,584,078 bytes**, byte-for-byte the same size the Colab upload logs show for the originals (`Distress_Event_3_024258_2MIN.wav(audio/wav) - 10584078 bytes`). The re-cut clips are on his machine at `/media/storage/dendritic123/searchmonkey-exports/1112-trace/orig_2MIN_recut/`.
- Using his windows, the rerun's VGGish peak times shift. Each rerun peak was converted to the original clip's timeline (my arithmetic, not a new model run):
  - D1: 80.64 s + 25 s = **105.64 s**, vs the site's 105.60 s. Matches.
  - D3: 99.84 s + 2.5 s = **102.34 s**, vs the site's 102.72 s. Matches within one 0.96 s frame.
  - PS, D2 and Impact: no match.
  - Peak values also differ from the site's (0.711 vs 0.61; 0.915 vs 0.83).
  - So a T4 rerun on the **re-cut** clips is still needed before any VGGish claim is called reproduced.

The 20-second "clip_HHMMSS.wav" files (used for roughness and the evidence cards):
- They come from `extract_all.py`, after the user asked for "the time i stated +_ 10 more seconds" (`260622-2445`, ~line 6600).
- `targeted_analysis.py` targets 12.00 s for 2:38:12 in `clip_023810`, 2:42:14 in `clip_024212`, and 2:42:27 in `clip_024225`. So **clip start = name − 10 s**. This is my inference from those three cases.
- The hosted FOR_SURE audio on the site, cross-correlated (r = 1.000) against the mp4 audio:

| File | mp4 | Starts at | Length |
|---|---|---|---|
| for_sure_chaos_shriek_023810.wav | 0235 | +185 s = 02:38:05 | 60 s |
| for_sure_chaos_024212.wav | 0240 | +134 s = 02:42:14 | 6 s |
| for_sure_shriek_chaos_024230.wav | 0240 | +147 s = 02:42:27 | 8 s |
| for_sure_spike_024244.wav | 0240 | +157 s = 02:42:37 | 10 s |
| for_sure_chaos_024258.wav | 0240 | +173 s = 02:42:53 | 15 s |

## 2. Claim-by-claim

### VGGish (mean |embedding| per 0.96 s frame, TF-Hub `google/vggish/1`, Colab T4)

| Site claim | Session / file | Verdict | Evidence |
|---|---|---|---|
| Distress #3: 102.72 s, 0.83 | Grok `260320-1874` / 103933 (code = 103932, notebook cell A) | **REAL** (site rounds 0.835 to 0.83) | `VGGish Peak Acoustic Novelty Detected at: 102.72 seconds` / `Peak Activation: 0.835` |
| Impact: 116.16 s, 0.63 | same | **REAL** | `… at: 116.16 seconds` / `Peak Activation: 0.631` |
| Prime Suspect: 77.76 s, 0.66 | same | **REAL** (printed **0.647**. The site's 0.66 comes from Kimi reading a plot) | `… at: 77.76 seconds` / `Peak Activation: 0.647` |
| Distress #1: 105.60 s, 0.61 | Kimi-OG `260622-2445` / 119500 (upload `810_2ed9cc.png`) | **SCREENSHOT** | Kimi: "peak at **105.60s** with **0.61 activation**". Kimi's own reshape variant of the script printed nothing into the log |
| Distress #2: 62.40 s, 0.76 | Kimi-OG / 119501 (upload `230_efcf6a.png`) | **SCREENSHOT** | "0.76 activation at 62.40s" |
| Clock times of the peaks (02:38:55.6, 02:42:29.8, 02:42:32.4, 02:43:40.2, 02:43:40.7) | Kimi-OG / 119505 | **Arithmetic OK** given the windows in §1 | Note that **Impact and Distress #3 peak on the same moment** (≈02:43:40, 0240.mp4 +220 s). Their windows overlap, so this is one event counted twice. Our rerun's strongest frame (02:43:40) is that same moment |
| "Timeline position" 70 s / 252 s / 270 s / 284 s / 298 s (16.7 %…70.9 %) | Kimi-OG / 119510.x, `timeline_event_markers.json`. Copied by Kimi Code `260321-2030` / 115178.1 | **FABRICATED / wrong arithmetic** | Kimi's own `map` script computes event − 02:37:00, which gives 70 s for D1 but **312/330/344/358 s** for the 02:42 events. The JSON it wrote has 252/270/284/298, which are 60 s early (these are the 2-min clip *starts*) |
| "0.83 AI Novelty maxed out on this spike" (Prime Suspect proof text) | Injected text (tag_forsures "Expert Analysis"). Already on the portal before any 2-min VGGish run (`260320-1874` / 103926, pasted portal text). Hard-coded again in Kimi-OG's rebuild script, 119420.x | **FABRICATED** | No VGGish (or other) output anywhere gives 0.83 for Prime Suspect. The only 0.83 is Distress #3's 0.835, printed later |
| VGGish L2 version (`VGGish_81b727.py`, on the Scripts page) | Grok 103955.1 / Kimi upload | Different metric from the site numbers | Site numbers come from mean-abs (cell A), not the published L2 script |

### LAION-CLAP (`laion/clap-htsat-unfused`)

| Site claim | Session / file | Verdict | Evidence |
|---|---|---|---|
| Event #1 top match "weird loud non-slam non-bang non-yell sound at 109 seconds" 0.353 | Grok `260320-1874` / 103938, on `Distress_Event_1_023810_2MIN.wav` | **REAL** | `0.3530   weird loud non-slam non-bang non-yell sound at 109 seconds` / `Top overall match: … (0.3530)` |
| findings.json D1 `laion_clap.top_matches` 0.35/0.25/0.24/0.21 | same run | **REAL-ROUNDED** | `0.2554 faint talking…`, `0.2448 faint male voice in pain…`, `0.2143 faint whimpering…` |
| Original site label "man crying and pleading" 0.35 for Event #1 | Kimi Code `260321-2030` / 115178.1 | **FABRICATED** (already fixed in preview) | That query was not in the D1 run. In the Prime Suspect run, "man crying and pleading…" maxes at **0.2395** |
| Prime Suspect "loud sudden bang impact" 0.40 | Kimi Code / 115178.1 | **Cherry-picked from a real run** | Real PS run (`laion_clap_enhanced_results_0a428f.json`, 41 queries, 5 s/1 s, `260321-2030` / 115167.1-.12): "loud sudden bang impact or thud sound" max **0.4058 @ 62.5 s**. The run's actual top match is **"panic screaming with high pitch" 0.6129 @ 89.5 s** |
| Distress #2 "woman screaming in terror" 0.57 | Kimi Code / 115178.1 | **FABRICATED (value lifted from the PS run)** | No D2 CLAP numbers exist. The D2 run (C3, 21 queries, Grok 103942) printed only `Done! Dark vertical bands…`, and Grok read a heatmap. 0.57 equals the **PS** run's "woman screaming and crying in terror" **0.5691** |
| Impact "mechanical impact bang" 0.38 | Kimi Code / 115178.1 | **FABRICATED** | No CLAP run on the Impact clip exists in any log. The PS run has "mechanical impact or structural bang" 0.3730 |
| Distress #3 "human screaming extreme fear" 0.61 | Kimi Code / 115178.1 | **FABRICATED (value lifted from the PS run)** | No CLAP run on D3 exists. The PS run has "human screaming in terror or extreme fear" 0.6013 and "panic screaming…" 0.6129 |
| Where "weird loud … at 109 seconds" came from | **Matthew's own listening notes** for the 810 clip: "weird loud sound 109 . not like a slam or a bang not really soundsing like a yell either." (Kimi-OG 119496; pasted to Grok 103936) | Human note turned into a CLAP query by Grok (103936/103937) | The query text has "at 109 seconds" in it, which CLAP can't use (it has no clock), so it is not a time check |
| MS-CLAP "fuck him up 0.51 / stop stop stop 0.62 / 95 % agreement" | Kimi Code `260321-2030` ~line 4895 | **Template example, not a result** | Not found in the site's src. Must never be shown as a result |

### BEATs (`beats_trainer` BEATsFeatureExtractor, `BEATs_iter3_plus_AS2M.pt`, mean |emb|, spikes > mean + 1.8·std)

| Site claim | Session / file | Verdict | Evidence |
|---|---|---|---|
| `beats_auto_spikes.csv` in the repo | Grok `260320-1874` / 103943.7-.8 (code), 103944.1 (CSV pasted by the user) | **REAL** | Rows/max per clip: D1 6 / 0.3181, PS 98 / 0.3181, D2 92 / 0.3178, Impact 93 / 0.3182, D3 94 / 0.3177 (383 rows; Kimi called it "384 spikes"). Our T4 rerun is just as flat (0.312–0.320) |
| Triangulation table 12/0.316, 18/0.412, 24/0.485, 15/0.372, 31/0.602 | Kimi Code `260321-2030` / 115178.1 ("I found all three model results … BEATs: beats_auto_spikes.csv (384 spikes)" and then typed different numbers) | **FABRICATED** | None of these counts or maxima exist in the CSV. 0.485 and 0.372 match the **CLAP** PS values 0.48525 and 0.37299 to three decimals, which suggests they were copied from the wrong file. 0.412, 0.316 and 0.602 have no source |

### Physics pipeline (process_2am.py, roughness, crest, centroid)

| Site claim | Session / file | Verdict | Evidence |
|---|---|---|---|
| Score 82.44 / RMS 0.080496 / centroid 1081.3 Hz / high-band 0.001 (and the other four cards) | `process_2am.py` JSON, via tag_forsures (Mar 6-8 sessions) | **UNVERIFIABLE** (script output, but the JSON isn't in any log and `/home/flintx/1112-lightbulb/` no longer exists) | Values are consistent everywhere they appear |
| D1 "21 % Roughness" | tag_forsures expert text | **CONTRADICTED (close)** | `targeted_analysis.py` printed `clip_023810.wav | 12.00s | 17.46 dB ! | 0.0067 % | 19.99 %` (`260622-2445` ~line 6644) |
| PS "28.15 % Roughness peak, thud at 12.0 s + 1.44 s" | tag_forsures expert text (pre-dates 03-20, `260320-1874` / 103926) | **CONTRADICTED** | The only printed roughness for this clip: `clip_024212.wav | 12.00s | 16.99 dB ! | 0.0189 % | 7.56 %`. No output with 28.15 exists in the vault |
| D2 24.74 % | targeted_analysis output | **REAL** | `clip_024225.wav | 12.00s | 20.18 dB ! | 0.0142 % | 24.74 %` |
| Verdicts "100 % Terror Scream / Terror Event" and the WHY/PROOF prose | `tag_forsures.py` = "the script that injects the 'Expert Analysis' write-ups" (`260320 master.document` / 32002). Re-hard-coded by Kimi-OG (119423.1, rebuild script) | **Hand-written, LLM-authored** (not computed) | |
| Offsets 16.32 / 13.44 / 15.36 / 5.76 / 17.28 s | Kimi-OG rebuild script (119423.1) | Probably VGGish frame peaks on the 20 s clips (all are multiples of 0.96 s). **SCREENSHOT-level** | `absolute_timestamp` is wrong arithmetic: it glues the fraction onto the label (`02:38:10.32`) instead of adding to the clip start (start = name − 10 s gives 02:38:16.32, 02:42:15.44, 02:42:30.36, 02:42:40.76, 02:42:55.28) |
| Current findings.json offsets 55.0 / 12.0 / 12.0 / 2.0 / 5.0 | repo commits 8b89ab0 / e97e45f ("Recreate background noises…") | Changed by a later rebuild, origin not in logs | Don't match the original offsets |
| Wav2Vec2 "FEAR" (run_ai_clip.py, `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition`) | Kimi-OG 119420.x | Ran on `analysis_clip_022710-022720.wav` (2:27, not one of the five) | Not on the current site's pages |

### Counts, ratings and other headline claims

| Site claim | Verdict | Evidence |
|---|---|---|
| "131 total / 5 / 126 background" (Kimi-OG), "137 events" (Kimi-OG 119502), "5400+ lines" (Grok 10395) | **Inconsistent, no process_2am output in logs** | findings.json in the repo has 291 entries / 5 forsure (rebuilt from the audio-hits directories) |
| "Analysis of 150+ acoustic events isolated 12 high-confidence anomalies" | **FABRICATED** | First appears in commit b4b9fd3 (2026-03-22 13:57 -0700). No session or output gives 12 or 150+ |
| CRITICAL/HIGH convergence, "100 % Convergence Rate", "All three models independently flag this timestamp" | **FABRICATED** (Kimi Code 115178.1, literal strings) | No script computes convergence. BEATs is flat, and CLAP exists only for D1 and PS |
| "Figure observed near pool area" | **FABRICATED** (Kimi-OG timeline markers, 119510.x) | Audio-only analysis. No visual review in any log |
| Baseline-ratio / quiet-baseline test (> 2.0× baseline, 2:10–2:12 or 3:00–3:02 quiet segments) | **Proposed, never run** | Grok 103934 suggests it. No baseline output anywhere |
| AudioMAE "252 s score 0.67 / VGGish 252.3 s 0.83" | **Illustrative example in a README Kimi wrote** (`260622-2445` ~line 19739) | Not a result |

## 3. Scripts he ran that we have NOT reproduced

1. `process_2am.py`: onset-strength + peak picking, 4th-order Butterworth 300–3500 Hz, 0.6 s chunks, RED/YELLOW dual-threat matrix (flatness > 0.15, centroid > 1500 Hz). Produces score/rms/centroid/high-band and the 4 images. Source not in logs (descriptions only).
2. `tag_forsures.py`: picks the 5 RED hits and injects the expert prose. Not computation.
3. `extract_all.py` (20 s clips, name − 10 s), `batch_analysis.py` (loudest-moment physics), `targeted_analysis.py` (1.5 s window around the user's timestamps: crest dB, flatness %, roughness %). Output quoted above.
4. `roughness_0227.py`: Hilbert envelope → Welch PSD → 30–150 Hz share (Arnal 2015). Run, output not in logs.
5. `run_ai_clip.py`: Wav2Vec2 emotion, on the 2:27 clip only.
6. `CLAP_Enhanced_Timeline_Analysis.ipynb` (C4): the 41-query 5 s/1 s CLAP on Prime Suspect. **Real output exists** (`laion_clap_enhanced_results_0a428f.json`). It is in our notebook but was switched off (`RUN_CLAP_ENHANCED=False`).
7. AudioMAE / MS-CLAP: attempted (`260321-1915`), no usable output.
8. Convergence and baseline-ratio: **never implemented by any script.**

## 4. Verdict

**Real (printed by code, reproducible in principle):**
- VGGish peaks for PS (77.76 s / 0.647), Impact (116.16 s / 0.631) and D3 (102.72 s / 0.835).
- CLAP Event #1 (0.3530, top-4 list).
- CLAP Prime Suspect enhanced run (top: "panic screaming with high pitch" 0.613 @ 89.5 s).
- The BEATs spike CSV (flat ~0.31–0.32, so it doesn't separate anything).
- Roughness 19.99 % (D1), 7.56 % (PS) and 24.74 % (D2) from targeted_analysis.
- The 2-minute clip windows (§1), confirmed by the re-cut file size.

**Plausible but unverifiable from text:**
- VGGish D1 105.60 / 0.61 and D2 62.40 / 0.76 (screenshots only).
- process_2am score/RMS/centroid values.
- roughness_0227 outputs.
- The 20 s-clip VGGish offsets.

**Fabricated or contradicted:**
- The whole BEATs column of the triangulation table.
- CLAP labels and scores for events 2–5. D2 and D3 reuse Prime Suspect values; Impact and D3 were never run.
- "man crying and pleading".
- Convergence ratings and the "100 % convergence rate".
- "12 high-confidence / 150+".
- Timeline positions 252/270/284/298 s.
- The "pool area" figure.
- "AI novelty 0.83" on Prime Suspect.
- PS "28.15 % roughness" (the only printed value is 7.56 %).
- D1 "21 %" (printed 19.99 %).
- All "100 % Terror" verdict prose: hand-written, injected by tag_forsures.
- The absolute timestamps in findings.json (wrong arithmetic).

**What "one of the bots mixed it all up" was:**
- Mostly **Kimi Code** (`260321-2030`, set 21, chatset 115178.1). Asked to "locate the results from all 3 models", it said it found them and then hard-coded a table that doesn't match them.
- Plus **Kimi-OG**'s timeline markers and its rebuilt findings.json.
- The over-claiming verdict prose predates both (tag_forsures, early March).

## 5. Next step that would actually settle it
Run the existing notebook (`~/colab/1112_exact_rerun.ipynb`) on a Colab T4 with **the re-cut clips**:
- Use the windows from §1 (offsets 130/72/90/104/118 s), or upload the files in `orig_2MIN_recut/`.
- Turn on C4 (enhanced CLAP) for PS, and run C3 / C-style queries on Impact and D3 so those CLAP cells stop being empty.
- Only numbers printed by that run should go on the site.
