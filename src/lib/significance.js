// Per-event figures. EVERY number here was printed by code in the clean Colab T4 rerun of
// 2026-11-28 (exact original inputs; logs in /verified/*.txt) or by targeted_analysis.py
// (roughness). Nothing is read off a plot, and nothing is typed in by hand.
//
// Clip windows: each model input is a 120 s cut that starts 60 s before the event label.
//   D1 = 0235.mp4 (starts 02:35:00) +130 s; PS/D2/Impact/D3 = 0240.mp4 (starts 02:40:00) +72/+90/+104/+118 s.
// Clock time of a model hit = clip start + seconds-into-clip.
//
// Tiers (amber importance) are computed from the verified numbers, not assigned by hand:
//   'critical' (★★★ strongest verified signal): VGGish peak >= 0.80 OR CLAP top score >= 0.60
//   'high'     (★★☆ verified signal): everything else that was reproduced
export const RUN_DATE = '2026-11-28';

export const triangulationData = [
  { id: "810", evidence_id: "for_sure_chaos_shriek_023810", name: "Distress Event #1", label: "02:38:10",
    clip: { file: "Distress_Event_1_023810_2MIN", mp4: "0235.mp4", offset: 130, start: "02:37:10", end: "02:39:10" },
    hosted: "0235.mp4 +185 s → 02:38:05, 60 s",
    vggish: { peak: 0.608, at: 105.60, clock: "02:38:55.6" },
    beats: { spikes: 6, min: 0.3171, max: 0.3181 },
    clap: { label: "weird loud non-slam non-bang non-yell sound at 109 seconds", score: "0.26–0.38", scoreNum: null,
            run: "whole clip, 11 queries, seeds 0–4 (CLAP hears a random 10 s of the 120 s)",
            note: "Top label in every seeded run, but the score moves with the seed: 0.3175, 0.2589, 0.3181, 0.3224, 0.3767. The original (unseeded) run printed 0.3530, inside that range. The query is Matthew’s own listening note; CLAP cannot use the “109 seconds” part.",
            chunk: { label: "loud yelp not anger", score: 0.383, at: 67.5, clock: "02:38:17.5", run: "15 s chunks, 9 queries" } },
    roughness: "19.99%",
    caveat: "Cut from the quieter 0235 file: about 18 dB lower in level than the other four clips, so its activation values are not comparable to theirs." },
  { id: "212", evidence_id: "for_sure_chaos_024212", name: "Prime Suspect #1", label: "02:42:12",
    clip: { file: "Prime_Suspect_024212_2MIN", mp4: "0240.mp4", offset: 72, start: "02:41:12", end: "02:43:12" },
    hosted: "0240.mp4 +134 s → 02:42:14, 6 s",
    vggish: { peak: 0.647, at: 77.76, clock: "02:42:29.8" },
    beats: { spikes: 98, min: 0.3125, max: 0.3181 },
    clap: { label: "panic screaming with high pitch", score: "0.602", scoreNum: 0.602, at: 87.5, clock: "02:42:39.5",
            run: "5 s windows / 1 s hop, 41 queries (no random crop at this length)",
            note: "Original March run printed 0.613 at 89.5 s. Next best: “female screaming loudly in fear” 0.583, “woman screaming and crying in terror” 0.570, “human screaming in terror or extreme fear” 0.566 (all at 87.5 s).",
            also: [["female screaming loudly in fear", 0.583], ["woman screaming and crying in terror", 0.570], ["human screaming in terror or extreme fear", 0.566]] },
    roughness: "7.56%",
    caveat: "Overlaps heavily with the Distress #2, Impact and Distress #3 clips (all cut from 0240.mp4)." },
  { id: "230", evidence_id: "for_sure_shriek_chaos_024230", name: "Distress Event #2", label: "02:42:30",
    clip: { file: "Distress_Event_2_024230_2MIN", mp4: "0240.mp4", offset: 90, start: "02:41:30", end: "02:43:30" },
    hosted: "0240.mp4 +147 s → 02:42:27, 8 s",
    vggish: { peak: 0.768, at: 62.40, clock: "02:42:32.4" },
    beats: { spikes: 92, min: 0.3120, max: 0.3178 },
    clap: { label: "overall chaotic multi-person distress yelling screaming and impacts", score: "0.460", scoreNum: 0.460, at: 67.5, clock: "02:42:37.5",
            run: "15 s chunks / 10 s hop, 21 queries (random 10 s crop per chunk, seed 0)" },
    roughness: "24.74%",
    caveat: "Overlaps heavily with the Prime Suspect, Impact and Distress #3 clips." },
  { id: "244", evidence_id: "for_sure_spike_024244", name: "Impact Event #1", label: "02:42:44",
    clip: { file: "Impact_Event_024244_2MIN", mp4: "0240.mp4", offset: 104, start: "02:41:44", end: "02:43:44" },
    hosted: "0240.mp4 +157 s → 02:42:37, 10 s",
    vggish: { peak: 0.631, at: 116.16, clock: "02:43:40.2" },
    beats: { spikes: 93, min: 0.3122, max: 0.3182 },
    clap: { label: "overall chaotic multi-person distress yelling screaming and impacts", score: "0.455", scoreNum: 0.455, at: 57.5, clock: "02:42:41.5",
            run: "15 s chunks / 10 s hop, 21 queries (random 10 s crop per chunk, seed 0) · first CLAP run on this clip" },
    roughness: null,
    caveat: "Its VGGish peak (02:43:40.2) is the same moment as Distress #3’s (02:43:40.7): one sound, seen in two overlapping clips." },
  { id: "258", evidence_id: "for_sure_chaos_024258", name: "Distress Event #3", label: "02:42:58",
    clip: { file: "Distress_Event_3_024258_2MIN", mp4: "0240.mp4", offset: 118, start: "02:41:58", end: "02:43:58" },
    hosted: "0240.mp4 +173 s → 02:42:53, 15 s",
    vggish: { peak: 0.835, at: 102.72, clock: "02:43:40.7" },
    beats: { spikes: 94, min: 0.3126, max: 0.3177 },
    clap: { label: "overall chaotic multi-person distress yelling screaming and impacts", score: "0.392", scoreNum: 0.392, at: 47.5, clock: "02:42:45.5",
            run: "15 s chunks / 10 s hop, 21 queries (random 10 s crop per chunk, seed 0) · first CLAP run on this clip" },
    roughness: null,
    caveat: "Highest VGGish peak of the five, at 02:43:40.7, about 41 s after its 02:42:58 label. The same moment is Impact’s peak." },
];

export const triFor = (evidenceId) => triangulationData.find(t => t.evidence_id === evidenceId);
export const tierOfTri = (t) => (t.vggish.peak >= 0.80 || (t.clap.scoreNum ?? 0) >= 0.60) ? 'critical' : 'high';

export function levelOf(finding) {
  if (!finding.is_forsure) return 'off';
  const t = triFor(finding.evidence_id);
  return t ? tierOfTri(t) : 'high';
}
export const levelLabel = { critical: 'Strongest verified ★★★', high: 'Verified ★★☆', support: 'Supporting', off: 'Ruled out' };
export const anchorOf = (finding) => `ev-${finding.folder.replace(/^FOR_SURE_/, '')}`;
export const clockOf = (iso) => iso.slice(11, 19);
export const plotOf = (t) => `/verified/${t.clip.file}_VGGISH.png`;
export const beatsPlotOf = (t) => `/verified/${t.clip.file}_BEATS.png`;
export const clapPlotOf = (t) => ({ "810": "/verified/clap_C2_D1_heatmap_v2.png", "212": "/verified/clap_C4_PS_heatmap_v2.png",
  "230": "/verified/clap_C3_D2_heatmap_v2.png", "244": "/verified/clap_C3_IMP_heatmap_v2.png", "258": "/verified/clap_C3_D3_heatmap_v2.png" })[t.id];
