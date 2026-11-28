# 1112-lightbulb: audio preparation chain (camera file -> model input)

Prepared 2026-11-28 (PT). Read-only. Sources: Search Monkey vault (`vault.db`), the session dumps in `/workspace/1112-trace/dump/`, Matthew's raw Kimi session log (`~/.kimi/sessions/adbff81c.../e68e58f7-.../wire.jsonl`, which holds real tool output such as `ls -la`), his disk, and a fresh re-cut done today.
Refs are `session / chatset` (vault ids). Line numbers refer to `/workspace/1112-trace/dump/<session>.txt`.
Marks: **FOUND** = quoted from a log or measured today. **INFERRED** = follows from found facts, not stated. **UNKNOWN** = not in any log or on disk.

## 0. Bottom line

1. **No enhancement was found anywhere in the chain that fed VGGish, BEATs or CLAP.** Not gain, normalize, loudnorm, high/low/band-pass, EQ, noise reduction, compression, speed/pitch, vocal isolation (Demucs/Spleeter/UVR) or de-clip. The only processing is: ffmpeg cut and decode -> 44.1 kHz mono 16-bit WAV -> uploaded to Colab as-is -> each model's own in-code resampling. (Section 6 lists what I searched. "Not found in the logs" is not proof it never happened off-record, but I found no sign of it.)
2. **The camera audio is low quality at the source: AAC, 8000 Hz, mono, ~27-28 kb/s.** ffmpeg upsampled it to 44.1 kHz, so there is no real content above 4 kHz in any model input. I measured the energy above 4.1 kHz at 30 dB or more below the speech band in every clip.
3. **Our `orig_2MIN_recut/` clips use the same source files, offsets, command and flags as Kimi's script.** They match the original upload size to the byte (10,584,078). They are **very probably** the same audio, but I cannot prove it byte-for-byte, because his original `deep_dive_final/*.wav` no longer exists on any disk I can reach (the whole `~/1112-lightbulb/` project directory is gone). Details in section 7.
4. **What did NOT match before:** our first re-analysis cut different windows, and the notebook feeds the models 16 kHz / 48 kHz files made by ffmpeg. The originals fed 44.1 kHz WAVs and let each model resample in-code (different resamplers). Upload the 44.1 kHz recuts untouched to match the original path (section 8).
5. **Two things in the model code matter more than the audio prep** (section 5): CLAP's processor silently crops anything longer than 10 s to a *random* 10 s window, and no step levels the clips (Distress #1 is about 18 dB quieter than the other four).

## 1. Source files

| What | Where | Facts |
|---|---|---|
| Camera files used for the five 2-min clips | Kimi log names them `/home/flintx/1112-lightbulb/raw-mp4s/nov13-2022-2.35.00.mp4` and `...2.40.00.mp4` (260622-2445 / 119494.1, dump lines 15956 and 16000). That folder no longer exists. | FOUND in ffmpeg banners. |
| Same files on his disk today | `/home/flintx/Downloads/1112-src/0235.mp4`, `0240.mp4` (also `0230.mp4`, `0245.mp4`). md5s listed under the table | FOUND |
| Banner in the log vs ffprobe today | `2.35.00`: Duration 00:05:00.00, 1985 kb/s, 2304x1296 h264 12 fps, audio **aac (LC) 8000 Hz mono fltp 27 kb/s**. `0235.mp4` today: identical. `2.40.00`: Duration 00:04:59.39, 2143 kb/s, 12.09 fps, audio aac 8000 Hz mono **28 kb/s**. `0240.mp4` today: identical. | FOUND. This strongly suggests `0235.mp4` = `nov13-2022-2.35.00.mp4` and `0240.mp4` = `...2.40.00.mp4`. No checksum from the old files exists, so it is INFERRED. |
| Where they came from | Matthew, 260320-1874 / 103928: "this is raw foia audio straight from moscow police. not enhanced and not uploaded and ripped from youtube." File names in the FOIA folder are `..._Redacted.mp4`; they were renamed to `nov13-2022-2.35.00.mp4` style at some point (rename step UNKNOWN). | FOUND (his statement) |
| Court drive on his disk | `/media/storage/court/drive/12hvt6wdnylij7wxenwf2cqqtczm10ys/1112kingrd1255a-102p/`: `1112kindrd.11-13-220055-0230redacted.mp4` is a **2,462-byte stub**, `225a-335a/` is **empty**, `1112kingrdcam330a-430a/` holds 12 files named `2022-11-130330001669045534244.mp4` ... `...0425...mp4` (03:30-04:25). None of these are 2:35 / 2:40. | FOUND. They were **not** used for the five 2-min clips. |
| Older 10-20 s clips | `.../1112 King Rd Surveillance 0330 - 0425_NRN/225/2022-11-13 02_25_00_1669047745907_Redacted.mp4` (260306-1657) and `/home/flintx/1112kingrd/225` (260622-2445 / 119418.6). | FOUND in logs; folders not checked on disk (outside this task's scope). |

md5 today: `0230` a546cc5d..., `0235` c60de8d069dee4eb1caaf911dcd987f0, `0240` 06c4da2f7690b71f87c268aba8fbaa49, `0245` 8fd20817....

## 2. The extraction of the five `*_2MIN.wav` clips (what the three models were fed)

Who/where: Kimi-OG, session 260622-2445, chatsets 119488-119495 (dump lines ~15530-16360). Same events in Matthew's raw Kimi log (`wire.jsonl`, timestamps 1773990xxx = 2026-03-20 ~00:1x PT).

Order of attempts:
1. **119490 (line ~15669):** "1 minute before, 1 minute after" script. `ffmpeg -y -i SRC -ss "02:37:10.000" -t 120 -vn -acodec pcm_s16le -ar 44100 -ac 1 OUT`. Output name `*_DEEP_DIVE_2MIN.wav`. Not run as is.
2. **119493 (line ~15905), run as `2min-deepdive.py` at 12:13 AM:** same flags, `-ss 02:41:12` etc. as strings. **Result: all 5 empty** (`Output file is empty, nothing was encoded`, lines 15945-16190). Real cause: `-ss 02:37:10` means 2 h 37 min into a 5-minute file. Kimi blamed the position of `-ss`; that explanation is wrong, and the script already had `-ss` after `-i`.
3. **119494.1/.3 (line ~16215-16262), the fix:** offsets in seconds from the start of each file:

```
EVENTS = [
    ("nov13-2022-2.35.00.mp4", 130, "Distress_Event_1_023810"),   # 2:37:10
    ("nov13-2022-2.40.00.mp4", 72,  "Prime_Suspect_024212"),      # 2:41:12
    ("nov13-2022-2.40.00.mp4", 90,  "Distress_Event_2_024230"),   # 2:41:30
    ("nov13-2022-2.40.00.mp4", 104, "Impact_Event_024244"),       # 2:41:44
    ("nov13-2022-2.40.00.mp4", 118, "Distress_Event_3_024258"),   # 2:41:58
]
cmd = ['ffmpeg', '-y', '-i', src, '-ss', str(start_sec), '-t', '120',
       '-vn', '-acodec', 'pcm_s16le', '-ar', '44100', '-ac', '1', out_path]
```
   119495 repeats it as one script (`extract_2min.py`, output dir `deep_dive_final`). Output name `<name>_2MIN.wav`.
4. **Result on his disk (Kimi tool output `ls -la deep_dive_final/`, Mar 21 02:12 PT):** all five `*_2MIN.wav` = **10,584,078 bytes**, mtime **Mar 20 00:16**, all the same minute (one script run). 10,584,078 = 120 s x 44,100 x 2 bytes + 78-byte header, i.e. **44.1 kHz, mono, 16-bit, exactly 120 s**. FOUND. (The 12:13 AM run made empty files; 00:16 is the successful run. A 1,001-byte root-owned `2min-deepdive.py` with mtime Mar 20 00:16 sits next to them in the same listing; its content is UNKNOWN but it is probably the script that wrote them.)
5. **Which offsets produced the final files:** the 130/72/90/104/118 script is the only working version in the logs, and the file sizes show the windows fit inside the source files. Direct proof of the exact offsets is not in the logs: INFERRED, high confidence.

Per-clip chain (all five: `ffmpeg -i <src> -ss <N> -t 120 -vn -acodec pcm_s16le -ar 44100 -ac 1`):

| Clip file | Source | `-ss` (s) | Window (clock time) | Event label | Label sits at |
|---|---|---|---|---|---|
| `Distress_Event_1_023810_2MIN.wav` ("810") | 2.35.00 / `0235.mp4` | 130 | 02:37:10 - 02:39:10 | 02:38:10 | 60 s |
| `Prime_Suspect_024212_2MIN.wav` | 2.40.00 / `0240.mp4` | 72 | 02:41:12 - 02:43:12 | 02:42:12 | 60 s |
| `Distress_Event_2_024230_2MIN.wav` | 2.40.00 | 90 | 02:41:30 - 02:43:30 | 02:42:30 | 60 s |
| `Impact_Event_024244_2MIN.wav` | 2.40.00 | 104 | 02:41:44 - 02:43:44 | 02:42:44 | 60 s |
| `Distress_Event_3_024258_2MIN.wav` | 2.40.00 | 118 | 02:41:58 - 02:43:58 | 02:42:58 | 60 s |

No filter flag (`-af`) is used anywhere in this command. The four clips cut from 0240 overlap each other heavily (offsets 72-118 s, each 120 s long), so most of the audio is shared between Prime Suspect, Distress #2, Impact and Distress #3.

Other facts about what was uploaded:
- Matthew uploaded the same files to Colab by `files.upload()`; Colab listing in 260320-1874 / 103933: `Distress_Event_3_024258_2MIN.wav(audio/wav) - 10584078 bytes, last modified: 3/20/2026`. Same size for Impact and Prime Suspect. FOUND. Later BEATs cells read `/content/<name>_2MIN.wav` (103948).
- Names with `(1)`, `(2)`, `(3)` (e.g. `Distress_Event_1_023810_2MIN (1).wav`) are Colab's re-upload renames of the same file (103937-103939). The size of the D1 re-uploads is not shown, so "same bytes" is INFERRED.
- No `*_enhanced`, `*_clean`, `*_boost`, `*_denoised` WAV exists in the logs for this chain. `quiet_baseline_2min.wav` was proposed by Grok (103943.2, 103949) and Matthew replied "i dont got no fucking quiet file wtf" (103950): it never existed.
- Later 5 s / 8 s spike clips (`clip_beats_spikes.py`, 103946, `-ar 16000 -ac 1`, centered on BEATs spikes) were for listening. They did not feed any reported number. INFERRED from the logs; no output of that script was found.

## 3. Sample rate and channel chain (what each model sees)

```
AAC LC, 8000 Hz, mono, 27-28 kb/s (camera)            <- ffprobe on 0235/0240, same banner in Kimi log
  -> ffmpeg decode, swresample 8k -> 44.1k, s16        <- "-ar 44100 -ac 1 -acodec pcm_s16le" (default resampler)
  -> 2MIN.wav, 44.1 kHz mono PCM16, 120.00 s            <- 10,584,078 bytes
  -> uploaded to Colab unchanged
     VGGish (run A, the 0.835 / 0.631 / 0.647 numbers): librosa.load(path, sr=16000, mono=True); model(y)    [103932]
     BEATs  (beats_trainer extractor)                  : torchaudio.load; Resample(44100->16000) if sr != 16000; mean over channels   [103943.7]
     CLAP   (laion/clap-htsat-unfused)                 : librosa.load(path, sr=48000, mono=True); ClapProcessor(..., sampling_rate=48000)   [103937-103942]
```
- FOUND. No amplitude scaling, normalization, filtering or trimming before any of the three. Resamplers: librosa default (version unknown; `soxr_hq` in librosa >= 0.10), `torchaudio.transforms.Resample`, and ffmpeg's swresample for the first step. Library versions in the original Colab runs are UNKNOWN.
- Because the source is 8 kHz, there is nothing above 4 kHz to resample. Measured today on the recuts (ffmpeg astats): RMS above 4.1 kHz is -50.8 dB (D2, D3, Impact, PS) and -65.3 dB (D1), against -20.9 dB (-39.0 dB for D1) below 3.9 kHz.

## 4. Per-model in-code preprocessing (exact code)

**VGGish, run A (printed 102.72s/0.835, 116.16s/0.631, 77.76s/0.647; 260320-1874 / 103932-103933).**
```
y, sr = librosa.load(clip_path, sr=16000, mono=True)
embeddings = model(y)                       # TF Hub vggish/1, whole 120 s passed in one call
activation = np.mean(np.abs(embeddings.numpy()), axis=1)
peak_time = np.argmax(activation) * 0.96
```
No normalization. The TF Hub model does its own log-mel framing (0.96 s non-overlapping frames).

**VGGish, other variants in the logs (do not mix them):**
- Run A2 / the published `VGGish_81b727.py` and today's `~/Downloads/vggish_analysis.py` (Nov 27): `scipy.io.wavfile.read`, `scipy.signal.resample` (FFT resample, not librosa's), int16/32768, **L2 norm** of embeddings.
- Kimi `colab_vggish_roughness.py` (written for the 20 s `clip_024225.wav`, wire.jsonl ts 1773962666): `librosa.load(sr=16000)`, per-frame `frame / (max(abs(frame)) + 1e-10)` (**peak-normalizes every 0.96 s frame**), one embedding per frame, L2 norm, then **min-max scaled to 0-1**. Output is relative only; its values cannot be compared with run A.
- Kimi `generate_vggish_timeline.py` (7-min master timeline): `librosa.load(sr=16000)`, frames reshaped to `(n, 15360)` and passed as one batch, mean-abs. I found no run output for it in the logs. The 7-min input was `ffmpeg -i nov13-2022-2.35.00.mp4 -ss 00:02:00 -t 420 -vn -acodec pcm_s16le -ar 44100 -ac 1 master_timeline_0237_0244.wav` (119507.1, line ~17358; 02:37:00-02:44:00). Whether `vggish_timeline_0237_0244.json` came from a real run: UNKNOWN.

**BEATs (CSV `beats_auto_spikes.csv`; 103943.7/.8):**
```
waveform, sr = torchaudio.load(filepath)
if sr != 16000: waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
if waveform.shape[0] > 1: waveform = torch.mean(waveform, dim=0, keepdim=True)
output = beats_model.extract_features(waveform)          # no padding mask; whole 120 s in one pass
activation = np.mean(np.abs(embeds), axis=1);  spikes: activation > mean + 1.8*std
```
Inside `beats_trainer`/BEATs (upstream `ninanor/beats_trainer` `src/BEATs/BEATs.py`, read today, version used UNKNOWN): `waveform * 2**15` -> Kaldi fbank (128 mel, 25/10 ms) -> `(fbank - 15.41663) / (2 * 6.55582)`. Fixed global mean/std, so **absolute level matters**; there is no per-clip normalization.

**CLAP (`laion/clap-htsat-unfused`; 103937-103942, 103955):** `librosa.load(sr=48000, mono=True)`. Whole-clip run (C): the entire 120 s array goes to `ClapProcessor(text=..., audio=[audio], padding=True, sampling_rate=48000)`. Chunked runs (C2, C3): 15 s windows, 5 s overlap, chunks under 16000 samples skipped, each chunk passed the same way.
`preprocessor_config.json` for this model (fetched today): `"truncation": "rand_trunc"`, `"max_length_s": 10`, `"padding": "repeatpad"`. In the HF `ClapFeatureExtractor`, `rand_trunc` on longer audio does `idx = np.random.randint(0, overflow + 1); waveform = waveform[idx: idx + max_length]`. So:
- The whole-clip run scores a **random 10 s crop of 120 s** (about 8 % of the clip), different on every run unless seeded (no seed in the script).
- Each 15 s chunk is scored on a **random 10 s crop**. The reported "chunk centered at 37.5 s / 67.5 s" is a 15 s window of which only 10 s was heard, from a random offset.
This is read from the HF source (current main) and the model's config; the transformers version in his run is UNKNOWN, but the behaviour has been the default for this model. It would explain why the same code gave 0.353 (his run) and 0.365 (our T4 rerun) for "weird loud non-slam non-bang non-yell sound" on Distress #1. Not tested. A seeded rerun would confirm it.

## 5. The physics scripts (roughness / crest / flatness), separate from the three models

- `forensic_filter` = 4th-order Butterworth **band-pass 300-3500 Hz** (`scipy.signal.butter` + `lfilter`) in `process_2am.py`, `analyze_labeled_clips.py` (119413.x, dump line ~384) and the "forensic proof demo" `roughness`-style script (119420.2/.3, dump 2189-2260: `y, sr = librosa.load(filepath, sr=None)`, `y_filtered = forensic_filter(y, sr)`, `roughness = calculate_roughness(y_filtered, sr)` = Hilbert envelope -> Welch PSD -> share of power in 30-150 Hz). **This filter is applied to the copy used for the metric only.** The WAV saved for listening and for the models stays `y_raw` (`sf.write(audio_path, y_raw, sr)`, 119413.3). FOUND.
- The 10-20 s clips (`clip_023810.wav`, `clip_024212.wav`, `clip_024225.wav`, `clip_022710.wav`, `for_sure_*.wav`) were made by Windsurf-agent scripts (`extract_all.py`, `process_2am.py`, `reextract_all_clips.py`; 260622-2445 pasted blocks). The `extract_all.py` source is NOT in the logs. `reextract_all_clips.py` (dump line 1837+) loads the mp4 with `librosa.load(source_path, sr=None, mono=True)` and writes `sf.write(audio_path, clip_audio, sr)`, which keeps the native 8000 Hz; `process_2am.py` variants use `-ar 44100 -ac 1` (two versions in the logs; one of them, the "TREVINO FORENSIC AUDIO ANALYSIS SYSTEM v2.0" block pasted at 119446.1-.2, dump line 9761, adds `-af highpass=f=80,lowpass=f=8000`; Matthew pasted it with "or this?", so it is a candidate, and there is no evidence it was run). The VGGish "0.56 at 15.36 s" and roughness 19.99 % / 7.56 % / 24.74 % results come from these shorter clips, **not** from the `*_2MIN.wav` files.
- `analysis_clip_022710-022720.wav` ("2:27 clip"): `ffmpeg -i "<...>/225/2022-11-13 02_25_00_1669047745907_Redacted.mp4" -ss 00:02:10 -t 10 -c copy analysis_clip_022710-022720.mp4`, then opened in Audacity (260306-1657). `-c copy` = no re-encode. The `.wav` (159,794 bytes, Mar 8 18:01 per Kimi's `ls`) is ~10 s at ~8 kHz, 16-bit mono (INFERRED from size only); how the mp4 became that wav is UNKNOWN. It went into Wav2Vec2 and an early VGGish run only.
- Audacity appears in the logs only as a viewer launched on that 10 s clip; no Audacity export/effect is recorded. VLC (flatpak) is how Matthew listened ("this is how i run vlc", Kimi wire). Listening-side volume has no effect on model inputs.

## 6. What I searched and what turned up

Vault FTS sweep over the case sessions (`prep_sweep.py`, 69 hit groups) plus regex passes (ffmpeg flags, filter/denoise/isolate names, `_2MIN`) over the Kimi wire/context logs and the 260622-2445 / 260320-1874 / 260321-2030 dumps. Terms covered across these passes: ffmpeg, sox, pydub, audacity, noisereduce, demucs, spleeter, uvr, rnnoise, highpass, lowpass, bandpass, loudnorm, dynaudnorm, compand, afftdn, volume=, equalizer, atempo, normalize, amplify, gain, boost, enhance, denoise, isolate, `_enhanced/_clean/_boost`, `-ar`, `-ac`, 8000/16000/44100/48000, `_2MIN`, 810, 227, Redacted.
Hits that are real processing: (a) the ffmpeg cut/decode flags in section 2; (b) the in-code resampling in section 4; (c) the band-pass inside the physics scripts (section 5, metric-only); (d) the unrun-as-far-as-I-can-tell `highpass=f=80,lowpass=f=8000` candidate (section 5).
Hits that are NOT processing of his audio: Grok/Gemini chat advice mentioning Demucs/Spleeter/denoise as suggestions (260320-1874 line ~312, 426) that were never followed up; third-party "enhanced footage" discussion; `y_clean` variable names (the band-passed copy); a VGGish PCA-whitening suggestion (never implemented).
Not found anywhere: any `*_enhanced`, `*_boost`, `*_denoised`, `810_*.wav` clip, a Demucs/UVR run, an Audacity effect or export, an Adobe step, or a gain change. There is no separate "2:27" 2-minute clip; `810` is just Matthew's shorthand for the 02:38:10 clip (his notes start "810 - talk thru first 20 seconds ...").
Disk search (`find /media/storage /home/flintx`, depth 7; names `*2MIN*`, `*enhanc*`, `*810*.wav`, `*227*.wav`, `master_timeline*`, `quiet_baseline*`, `*DEEP_DIVE*`): the only `*2MIN*.wav` files are our recuts. The Kimi session dir has 44 uploads (PNGs, `VGGish_81b727.py`, `BEATs_011f5b.py`, `LAION-CLAP_2c4e20.py`, a CLAP json) but no audio. The Colab Drive folder `/content/drive/MyDrive/1112-king` was not browsed (Matthew says it holds the mp4s); I did not look for older WAVs there.

## 7. Do our `orig_2MIN_recut` clips reproduce his model inputs?

Done today, on Matthew's machine, with ffmpeg 5.1.9 (Debian 12; the 2026-03 run used 5.1.8 / Lavf59.27.100), from `~/Downloads/1112-src/0235.mp4` and `0240.mp4`, using exactly the command in section 2:
- All five outputs are **byte-identical** (`cmp`, md5 equal) to the files already in `searchmonkey-exports/1112-trace/orig_2MIN_recut/`. So the recuts are the exact output of Kimi's command on his current mp4s.
- Format of each: pcm_s16le, 44,100 Hz, 1 channel, 00:02:00.00, 10,584,078 bytes. This equals the size, rate, channel count and duration of the originals.
- Level (ffmpeg astats): D1 RMS -39.0 dB, peak -10.5 dB; D2 -20.9 / -0.50; D3 -20.8 / -0.50; Impact -20.9 / -0.50; PS -20.9 / -0.50. Flat factor 0 on all (no clipping).

**Verdict:** the recut clips reproduce the original input *recipe* exactly: same source (probable, section 1), offsets, command, flags, sample rate, channels, length. **No processing was skipped, because none was applied.** Residual doubts, all small and unprovable from here:
1. Original WAV bytes are not available, so there is no waveform correlation or RMS comparison against them. (INFERRED equal, not measured.)
2. `0235.mp4` / `0240.mp4` match the logged banners (duration, bitrate, fps, audio bitrate) but there is no logged checksum.
3. ffmpeg 5.1.8 vs 5.1.9 AAC decode/resample; I expect identical output but did not test.
4. The exact offsets of the March run are INFERRED (section 2, point 5).
The decisive test is behavioural: run the **unchanged** VGGish run-A cell on these five WAVs. If Prime Suspect peaks at **77.76 s / 0.647**, Impact at **116.16 s / 0.631** and Distress #3 at **102.72 s / 0.835**, the recuts equal his inputs. Those three values are real printed output (103933).

## 8. Why last night's rerun did not match, and how to run the next one

- The first re-analysis cut its own windows from the camera files, so peak times could not line up.
- The notebook (`1112_exact_rerun.ipynb`) hands the models ffmpeg-made 16 kHz and 48 kHz mono files. The originals gave the models the 44.1 kHz WAVs and let librosa/torchaudio resample. The resamplers differ, and the 8 kHz source makes the difference small, but it is not zero.
- For the closest match: upload the five untouched 44.1 kHz files from `orig_2MIN_recut/` and keep `librosa.load(sr=16000)`, `torchaudio ... Resample` and `librosa.load(sr=48000)` exactly as in the original cells (section 4).
- For CLAP, fix `np.random.seed(...)` (and `torch.manual_seed`) before every call, or the numbers will move from run to run. To reproduce what the original did, leave truncation as is; to score the whole chunk, a separate run with `truncation="fusion"` or 10 s chunks would be needed (a new test, not a replication).
- BEATs/VGGish treat each clip's absolute level as meaningful. Distress #1 comes from the quieter `0235.mp4` and is about 18 dB lower in RMS than the other four. Any cross-clip comparison of activation values mixes level and content.
