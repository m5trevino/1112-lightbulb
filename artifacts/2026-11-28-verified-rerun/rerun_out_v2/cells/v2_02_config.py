# v2 CONFIG (NEW, paths only). Inputs = the five untouched 44.1 kHz recut WAVs (Kimi's exact ffmpeg command).
import os, hashlib, shutil
EXPECTED_MD5 = {
 'Distress_Event_1_023810_2MIN.wav':'b1b0447b599c1a84f06f44f2773a2ef6',
 'Prime_Suspect_024212_2MIN.wav':'3065a62823ac0e600e65a9acde8b8367',
 'Distress_Event_2_024230_2MIN.wav':'4b832e368e24041e7a34037bbd8083a3',
 'Impact_Event_024244_2MIN.wav':'0b2e84a1e02d06e8d8772e5b56c66bd5',
 'Distress_Event_3_024258_2MIN.wav':'3fcc80a7fca1ecb1f6c3d54d6c5cc638',
}
DRIVE_IN = '/content/drive/MyDrive/1112-king/orig_2MIN'
OUT_DIR  = '/content/drive/MyDrive/1112-king/rerun_out_v2'
os.makedirs(DRIVE_IN, exist_ok=True); os.makedirs(OUT_DIR, exist_ok=True)
for n, m in EXPECTED_MD5.items():
    d = os.path.join(DRIVE_IN, n); u = os.path.join('/content', n)
    if not os.path.exists(d) or hashlib.md5(open(d,'rb').read()).hexdigest() != m:
        assert hashlib.md5(open(u,'rb').read()).hexdigest() == m, f'md5 mismatch on uploaded {n}'
        shutil.copyfile(u, d)
    got = hashlib.md5(open(d,'rb').read()).hexdigest()
    print(f'{n:36s} {os.path.getsize(d):>9d} bytes md5 {got} {"OK" if got==m else "MISMATCH"}')
    assert got == m
CLIP_44K = {n[:-4]: os.path.join(DRIVE_IN, n) for n in EXPECTED_MD5}
# Path variables keep their old names so the model cells stay unchanged; they now point at the 44.1 kHz files.
INPUT_16K   = [CLIP_44K[k] for k in ['Distress_Event_1_023810_2MIN','Prime_Suspect_024212_2MIN','Distress_Event_2_024230_2MIN','Impact_Event_024244_2MIN','Distress_Event_3_024258_2MIN']]
CLAP_D1_48K = CLIP_44K['Distress_Event_1_023810_2MIN']
CLAP_D2_48K = CLIP_44K['Distress_Event_2_024230_2MIN']
CLAP_PS_48K = CLIP_44K['Prime_Suspect_024212_2MIN']
CLAP_IMP_44K = CLIP_44K['Impact_Event_024244_2MIN']
CLAP_D3_44K  = CLIP_44K['Distress_Event_3_024258_2MIN']
REQUIRE_GPU = True
import soundfile as sf
for p in INPUT_16K:
    i = sf.info(p); print(f'{os.path.basename(p):36s} {i.samplerate} Hz {i.channels} ch {i.duration:.2f} s {i.subtype}')
print('OUT_DIR =', OUT_DIR)
