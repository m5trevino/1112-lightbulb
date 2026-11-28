# 1112 rerun v2 (2026-11-28, 11:03-11:11 AM PST), Colab T4 session turbo-t4 (gpu-t4-s-usw1b1-2f1mi41ykhxfp, created by Matthew, Drive mounted by him ~10:59 AM PST). Stopped 11:11 AM PST.
Inputs: five 44.1 kHz recut WAVs, uploaded with `colab upload` to /content, md5-verified on the VM, copied to MyDrive/1112-king/orig_2MIN/.
Model cells: unchanged from rerun_cells (09 A, 11 A2, 13 B, 15 B2, 17 C, 19 C2, 21 C3, nb cells 24-30 C4); path variables now point at 44.1k files (in-code resampling: librosa 16k / scipy resample / torchaudio Resample / librosa 48k).
Only addition to CLAP: v2_seed.py (random, numpy, torch, cuda, transformers.set_seed) prepended to each CLAP cell. C seed 0 repeated -> identical 0.3175.
Other edits: C3 clip var CLAP_D2_48K -> C3_CLIP (D2 original; IMP, D3 NEW runs). C4 RUN_CLAP_ENHANCED=True. Readout-only dumps (dump_c.py, dump_clap.py).
Env fixes: (1) colab upload returns HTTP 500 when the remote parent dir does not exist -> upload into /content. (2) Transient local DNS failure at 11:05:59 killed client for B2 and the CLAP cells (kernel survived) -> rerun from B2 (master2.sh), run_v2.sh now retries on ConnectionError/NameResolution.
Outputs: Drive MyDrive/1112-king/rerun_out_v2/, flintx ~/colab/rerun_out_v2/, box /workspace/1112-rerun-v2/rerun_out_v2/. Logs in logs/.
