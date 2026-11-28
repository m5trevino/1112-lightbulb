# Verified-numbers rebuild (first deployed to the preview, then pushed to main on 2026-11-28 with Matthew's approval)

> Note: the paragraphs below were written when this was preview-only. The same source was later pushed to `main` and published at 1112-lightbulb.netlify.app. In the repo, `netlify.toml` is the repo's own (no proxy redirects), since /data, /timeline, /research, /scripts, /assets and /hits are served from the repo's `public/`.

Date: 2026-11-28 (PT). Approved by Matthew (t25s1).
Deployed: https://1112-lightbulb-skeuo-preview.netlify.app (Netlify project 291e1d97-…, deploy 6b0b3a8122c93805863a8944).
Production 1112-lightbulb.netlify.app and github.com/m5trevino/1112-lightbulb were **not touched**. Nothing was pushed.
Source: /workspace/1112-redesign/site. Local git: `a540ad5` = the 2026-11-27 text-fix state, `0a151b8` = this rebuild. Run `git -C site diff a540ad5 0a151b8` to see every change.

## Ground truth used
- /workspace/1112-rerun-v2/rerun_out_v2/logs (clean T4 rerun on the exact original 2-min clips): A_vggish_meanabs, B_beats + beats_auto_spikes.csv, C_seed0–4 (D1 whole clip), C2_D1, C3_D2 / C3_IMP / C3_D3, C4_PS.
- /workspace/1112-trace/TRACE.md (clip windows, roughness output, what was fabricated) and AUDIO_PREP.md (8 kHz source, no enhancement, CLAP random crop, D1 ≈ 18 dB quieter).
- The raw logs, the rerun plots and the BEATs CSV are now published on the preview under `/verified/` (logs renamed .log → .txt). No secrets in them; I checked for tokens and keys.

## Numbers now on the site (all printed by code)
| Event | Clip window (clock) | VGGish peak | BEATs | CLAP best match | Roughness |
|---|---|---|---|---|---|
| Distress #1 | 0235 +130 s = 02:37:10–02:39:10 | 0.608 @ 105.60 s = 02:38:55.6 | flat, 6 spikes 0.317–0.318 | “weird loud non-slam non-bang non-yell sound at 109 seconds”, 0.26–0.38 across seeds 0–4 (orig. 0.3530). Chunked: “loud yelp not anger” 0.383 @ 67.5 s | 19.99% |
| Prime Suspect #1 | 0240 +72 s = 02:41:12–02:43:12 | 0.647 @ 77.76 s = 02:42:29.8 | flat, 98 spikes 0.313–0.318 | “panic screaming with high pitch” 0.602 @ 87.5 s = 02:42:39.5 (orig. 0.613 @ 89.5 s). Next: female screaming loudly in fear 0.583, woman screaming and crying in terror 0.570, human screaming in terror or extreme fear 0.566 | 7.56% |
| Distress #2 | 0240 +90 s = 02:41:30–02:43:30 | 0.768 @ 62.40 s = 02:42:32.4 | flat, 92 spikes 0.312–0.318 | “overall chaotic multi-person distress yelling screaming and impacts” 0.460 @ 67.5 s = 02:42:37.5 | 24.74% |
| Impact #1 | 0240 +104 s = 02:41:44–02:43:44 | 0.631 @ 116.16 s = 02:43:40.2 | flat, 93 spikes 0.312–0.318 | same label 0.455 @ 57.5 s = 02:42:41.5 (first run) | — |
| Distress #3 | 0240 +118 s = 02:41:58–02:43:58 | 0.835 @ 102.72 s = 02:43:40.7 | flat, 94 spikes 0.313–0.318 | same label 0.392 @ 47.5 s = 02:42:45.5 (first run) | — |

The clock times match TRACE.md §1 and its peak-clock row (02:38:55.6 / 02:42:29.8 / 02:42:32.4 / 02:43:40.2 / 02:43:40.7). I recomputed each one as file start + offset + seconds into the clip.

## Changes by file
- **src/lib/significance.js**: rewritten as the single source of the numbers above (plus clip windows, hosted-excerpt positions and per-clip caveats). The fabricated `beats.siteSpikes/siteMax`, the unverified CLAP labels and the `convergence` field are gone. The **tier is now computed**: ★★★ “Strongest verified” when VGGish ≥ 0.80 or CLAP ≥ 0.60 (→ Distress #3, Prime Suspect #1). Everything else is ★★☆ “Verified”.
- **Home**: the hero now leads with the two strongest verified results (VGGish D3 0.835, CLAP PS “panic screaming with high pitch” 0.602) and states that BEATs is flat. The “three models converge” thesis is gone. The window reads 02:37:10–02:43:58. The ranked list is sorted by output strength, and each event shows label time, clip window, VGGish peak and its clock time, the CLAP label and score, BEATs as flat, and its caveat. “What matters most” is now “What the models actually show”. There's a new **Method & provenance** block. The supporting cards now show the real printed roughness values and say outright that no three-model convergence exists.
- **Cross-check page** (/triangulation, nav label renamed): new summary and readout matrix (VGGish / BEATs flat / CLAP / computed tier), a per-clip panel for each event with the rerun VGGish plot, CLAP heatmap and BEATs plot, and the run details (window size, seed, crop).
- **Evidence cards**: the “VERDICT: 100% …” headline, the WHY/PROOF prose and the “Data check” note are removed. The headline is now the printed VGGish/CLAP readout, tagged “Reproduced 2026-11-28 · model output, not a verdict”. The tri-strip shows VGGish, BEATs flat, CLAP and roughness. The transcript drawer is relabelled **“Analyst notes (Matthew’s listening notes, not model output)”**. The model drawer now shows the rerun plots. Images 01–04 and the RMS/centroid values are labelled as the older process_2am.py pipeline, not re-run. The source timestamp is now the label time plus the 2-min clip window instead of the wrong `absolute_timestamp` arithmetic. The hosted excerpt position comes from TRACE (e.g. 0240 +134 s → 02:42:14, 6 s).
- **Evidence page**: readouts are now “Events analysed (picked by Matthew)” and “2 of 3 models separate events”. The intro is rewritten. The glossary no longer claims “high shred = biological distress” or “1500–2000 Hz = shriek”.
- **findings.json**: `expert_analysis` (verdict/why/proof) removed from the 5 for-sure entries. D1 `laion_clap` now holds the original printed values (0.353 / 0.2554 / 0.2448 / 0.2143), plus notes on seed variance, the query coming from Matthew's own note, the chunked result and the level caveat. The old “Peak match at 109 seconds” and “LAION-CLAP confirms…” lines are gone.
- **timeline_event_markers.json**: positions corrected from 252/270/284/298 s to **312/330/344/358 s** after 02:37:00 (74.3/78.6/81.9/85.2%). D1 stays at 70 s. Descriptions now give clip window, VGGish peak and clock, and CLAP result. “CONFIRMED TERROR RESPONSE”, “SECONDARY DISTRESS SIGNAL” and “Maximum AI detection” are gone.
- **TimelineViewer**: critical markers now come from the computed tier. The coverage note now says the continuous trace is an original site file, not part of the rerun. Right-side marker labels are right-aligned so they stay inside the plot on mobile. The tooltip placeholder 0.76 is now “—”.
- **Methodology**: the “Example Convergence” table is replaced by “What the rerun actually showed” (D2 and D3 rows with real numbers). The intro and model specs no longer overclaim (“gold standard”, “finds hidden anomalies”). CLAP's 10 s random crop is listed. The full **Method & provenance** section has a clip-window table and links to the raw logs.
- **Limitations**: caveat 04 is rewritten as an audit-and-rerun summary of what was removed (the removed values aren't repeated). The shared null-result verdict and each ruled-out row are labelled “Original site text · early-March pipeline, not re-run”.
- **Scripts**: the VGGish snippet now shows the **mean-abs** metric (cell A) that produced every number on the site, with a note that the earlier page showed the L2 variant. The CLAP query examples are the real C3 queries, with a seed/crop note. The “exact code / no hidden steps” claim is replaced by “condensed versions of the notebook cells, re-run 2026-11-28”. The expected results are updated.
- **Research**: the thresholds are labelled as the project's own heuristics (not a validated standard). “Roughness > 40% = forensic proof” is removed. The convergence criteria are marked “never computed”.
- New components: `Verified.astro` (tag), `MethodProvenance.astro`. New `public/verified/` assets.

## Removed (fabricated or contradicted)
BEATs column 12/0.316, 18/0.412, 24/0.485, 15/0.372, 31/0.602 · CLAP events 2–5 (“loud sudden bang impact” 0.40, “woman screaming in terror” 0.57, “mechanical impact bang” 0.38, “human screaming extreme fear” 0.61) · CRITICAL/HIGH ratings and “100% convergence” · Prime Suspect “AI novelty 0.83” and the 0.66 rounding (now 0.647) · roughness 28.15% and 21% (also the unverifiable 23.72% / 12% / 21.05 dB / 16.22 dB prose) · “100% Terror …” verdicts · old “12 high-confidence / 150+” (already gone) · pool-area claim (already gone) · timeline positions 60 s early.

## Checks
- `npm run build` passes (8 pages).
- I grepped the built HTML (scripts and styles stripped) for 0.316, 0.412, 0.485, 0.372, 0.57, 0.61, 0.66, 0.83, 0.40, 28.15, 21%, CRITICAL, HIGH, 100%, convergence rate, 12 high, 150+, pool area, the four fake CLAP labels, Terror Scream/Event, and “Pending”. **0 hits** in page text. The only raw-HTML matches are unrelated: CSS `100%`, the continuous-timeline data points (e.g. 0.412781, 0.372634), log offsets like “@ 252.74s” on ruled-out rows, and an SVG path on Contact. “0.602” appears only as the real CLAP Prime Suspect score. “0.38” appears only in the “0.26–0.38” seed range.
- A numeric audit of every number in the text of Home, Cross-check, Methodology, Evidence and Scripts against the ground-truth set found nothing unexpected. The leftovers are file names (0235/0240), counts (291/286), transcript times, MD5/RMS/centroid from the older pipeline, and the continuous-trace stats (peak 0.611, avg 0.368, from the original site file, labelled as not re-run).
- Live: all pages return 200 (301 → trailing slash), and /verified/* serves. Production has no “0.835” anywhere (untouched). Mobile overflow check: no page-level horizontal scroll. The tables and code scroll inside their own panels.
- Screenshots: /workspace/1112-redesign-shots/verified/ (8 pages × desktop/mobile, plus *-top.png crops). The only console errors are the known GoatCounter 400s from the headless browser.

## Still not verified (left on the site, labelled)
- Images 01–04 (brick/mess/shred/shriek), RMS, centroid, high-band and the RED/YELLOW flags come from process_2am.py. The source isn't preserved and it wasn't re-run. Labelled “older pipeline, not re-run”.
- The 286 ruled-out events and their shared “failed the 20% Roughness threshold” text. Labelled “Original site text · early-March pipeline, not re-run”.
- The continuous 02:37–02:40 VGGish trace (vggish_timeline_0237_0244.json). Labelled as an original site file, not part of the rerun.
- Matthew's time-stamped listening notes. Kept, labelled as analyst notes, not model output.
- Original caveat text (“~50 feet from the residence”, “~30 s offset vs police timeline”) is unchanged. It isn't a model claim, but it's also unchecked.
- D1's original 0.3530 can't be reproduced exactly (unseeded random crop). It's shown as within the 0.26–0.38 seeded range.
