# Text fixes: preview only (1112-lightbulb-skeuo-preview)

Date: 2026-11-27 (PT). Deployed to https://1112-lightbulb-skeuo-preview.netlify.app (deploy 6b0a18aeff02bd79a7d586e1).
Production (1112-lightbulb.netlify.app) and GitHub were not touched. Nothing was pushed.
Source: /workspace/1112-redesign/site. A local git snapshot was taken before the edits, so `git -C site diff HEAD` shows every line changed.

## A. Corrections from existing data (type "a")

| # | Where | Before | After | Evidence |
|---|---|---|---|---|
| A1 | Home › Supporting findings › "The Signal" | "Analysis of 150+ acoustic events isolated **12 high-confidence anomalies** that align with the forensic timeline." | "Analysis of 291 acoustic events isolated **5 high-confidence events**; the other 286 were ruled out and are published on the Limitations page." (all numbers computed from findings.json) | findings.json: 291 entries, 5 `is_forsure` |
| A2 | Evidence › stats bar | "120+ Ruled Out" | "286/291 Ruled Out" (computed) | same |
| A3 | findings.json › Prime Suspect #1 (024212) › Forensic proof | "The AI Novelty detection maxed out at 0.83 exactly on this spike." | "The VGGish novelty peak for this clip is ~0.65–0.66 (at 77.76s in the 2-minute clip); the 0.83 maximum belongs to Distress Event #3 (02:42:58)." (rest of the sentence unchanged) | FOR_SURE_024212/clap/laion_clap_timeline.png (VGGish plot); 0.83 is in FOR_SURE_chaos_024258 |
| A4 | Triangulation data › Event #1 CLAP top match | "man crying and pleading" (0.35) | "weird loud non-slam non-bang non-yell sound at 109 seconds" (~0.35) | findings.json laion_clap.top_matches[0]; laion_clap/event_matches.png |
| A5 | timeline_event_markers.json › 024212 description | "SUSPICIOUS ACTIVITY: Figure observed near pool area during critical timeframe. Peak activation 0.66." | "Peak activation 0.66." | No source for the visual claim anywhere in the repo |
| A6 | timeline_event_markers.json + triangulation data › name | "Prime Suspect" | "Prime Suspect #1" (now matches findings.json) | findings.json evidence_name |
| A7 | Layout (every page) | Fake visitor counter (counts up from a hard-coded seed) | Removed. Component file deleted. The GoatCounter analytics script stays. | Audit item 8 |
| A8 | Triangulation › VGGish "Timeline Position" | 70s (16.7%) / 252s (60%) / 270s (64.3%) / 284s (67.6%) / 298s (70.9%) | Peak position read from each clip's saved VGGish plot: 105.6s / 77.76s / 62.40s / 116.16s / 102.72s "in 2-min clip" | Old values didn't match the clips or the clock times. New values come from the saved plots. Peak values (0.61/0.66/0.76/0.63/0.83) are unchanged. |

## B. Honest relabeling (nothing deleted; Matthew's ranking kept)

| # | Where | Before | After |
|---|---|---|---|
| B1 | Lamp labels (all pages) | "Critical ★★★" / "High ★★☆" | "Critical ★★★ (analyst)" / "High ★★☆ (analyst)" |
| B2 | Legend | "Rated CRITICAL in the site's three-model convergence matrix…" / "…rated HIGH convergence" | "Matthew's top-priority events (rated CRITICAL). Analyst assessment, pending re-analysis." / same wording for HIGH. Heading adds "(analyst's preliminary ranking)". |
| B3 | Home › ranked list heading | "ranked by the site's convergence rating" | "ranked by Matthew's assessment · preliminary" |
| B4 | Home › ranked rows | "BEATs N spikes", "CLAP "label" (score)" | Event #1 keeps its verified CLAP result. Other events show "CLAP pending". BEATs shows "pending" for all. |
| B5 | Home › "The Consensus" card | (text kept) | Adds a "Pending re-analysis" line: three-model agreement for these five hasn't been reproduced from saved outputs yet. |
| B6 | Triangulation › Executive summary | (prose kept) | Adds an "Analyst assessment · preliminary" note: no script computes the ratings yet; only the VGGish peaks and Event #1's CLAP are confirmed by saved outputs. |
| B7 | Triangulation › readouts | "5 Critical Events" · "100% Convergence Rate" | "5 Analyst-flagged events" · "Pending, Convergence rate (re-analysis)" |
| B8 | Triangulation › matrix + per-file panels: BEATs | 12/0.316, 18/0.412, 24/0.485, 15/0.372, 31/0.602 shown as fact | "Pending re-analysis". Small type shows the original site value and what beats_auto_spikes.csv actually has: 6/0.3181, 98/0.3181, 92/0.3178, 93/0.3182, 94/0.3177 (rows / max). |
| B9 | Triangulation › CLAP for events 2–5 | "loud sudden bang impact" 0.40, "woman screaming in terror" 0.57, "mechanical impact bang" 0.38, "human screaming extreme fear" 0.61 | "Pending re-analysis" + "unverified site label: …" (originals kept in small type) |
| B10 | Triangulation › column/conclusion | "Convergence" / "Convergence Level: X. All three models independently flag this timestamp…" | "Rating (analyst)" / "Rating: X [Analyst assessment · preliminary]. Analyst's conclusion, pending re-analysis: all three models…" ; hints show "BEATs pending · CLAP pending" |
| B11 | Image captions: Evidence (triangulation drawer, 5×) + Triangulation (5×) | "LAION-CLAP Similarity Heatmap" (clap/laion_clap_timeline.png) | "VGGish activation plot (2-minute clip) · file was previously mislabeled as a (LAION-)CLAP heatmap". Event #1's real laion_clap/similarity_heatmap.png caption is unchanged. |
| B12 | Evidence cards (5×) › verdict | "VERDICT: 100% Terror Scream." etc. (kept verbatim) | Adds a tag line under it: "Analyst verdict · preliminary [Pending re-analysis]" |
| B13 | Evidence cards (5×) › after "Why it's important / Forensic proof" | (roughness % prose kept verbatim) | Adds a "Data check" note: the roughness % figures aren't in saved outputs; Image 03 reads "Shred Score: 0.000" and Image 04 is a flat line at the clip's mean centroid (N Hz). Pending re-analysis. |
| B14 | Evidence tri-strip (5×) | VGGish / BEATs spikes / CLAP top match / Convergence | VGGish peak + plot position · BEATs "Pending" + CSV figures · CLAP verified (Event #1) or "Pending" + unverified label · "Rating … analyst · preliminary" |
| B15 | Evidence › Timeline viewer | (none) | Adds a "Data coverage" note: continuous audio/VGGish covers 02:37:00 to ~02:40:00 (187 points, last at 02:39:58.6); 02:42 markers are separate clips placed by clock time; pending re-extraction of the full 7 minutes. |
| B16 | Methodology › "Example Convergence" table | BEATs "24 spikes"/"31 spikes"; CLAP "woman screaming" (0.57)/"extreme fear" (0.61) | "Pending re-analysis" with the originals in small type, plus a note that the VGGish peaks match the saved plots. |
| B17 | Limitations › Known limitations | 3 caveats | Adds caveat "04 // Data audit (Nov 2026): items pending re-analysis", which lists the items above. |

## Not changed (deliberately)
- All of Matthew's verdict, "why", and proof prose is verbatim except the one 0.83 sentence (A3).
- The CRITICAL/HIGH split and the ranking order are unchanged. They're only labeled as his assessment.
- The marker descriptions for the other events (e.g. "Highest activation (0.76)") match the per-clip plots and were left as-is.
- Netlify function `visitor-count` is still in the source but nothing calls it.

## Verification (live preview)
- All 8 pages return 200.
- Live HTML check: no "150+", "120+", "12 high-confidence", "pool area", or "0.83 exactly". "Prime Suspect #1" appears ×4; "Pending" appears ×29 on Triangulation.
- Playwright functional test: 5/5 waveforms render; card player and sequence player toggle to pause; timeline tooltip shows; Limitations filter works (121 YELLOW rows); a ruled-out row's lazy images load and its player plays. No page errors.
- Known and expected: jumping to a 02:42 legend marker clamps to the end of the audio at ~02:39:59 (that's the data-coverage issue in B15).
- Screenshots: /workspace/1112-redesign-shots/text-fixes/*.png (8 pages × desktop/mobile). The only console errors are 400s from the GoatCounter analytics endpoint rejecting the headless browser, same as before.
