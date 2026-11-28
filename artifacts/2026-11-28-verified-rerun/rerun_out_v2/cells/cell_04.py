# NEW: installs + GPU check. pip lines are the ones your logs used (CLAP cells: transformers torch torchaudio librosa matplotlib numpy tqdm;
# VGGish: tensorflow-hub). beats_trainer is NOT in the logs as an install line (its import is); it comes from github.com/NINAnor/beats_trainer.
# Unpinned, like the logs. Run once, then (if pip upgraded anything) Runtime > Restart, and run from the config cell again.
import subprocess,sys; print(subprocess.run([sys.executable,'-m','pip']+['install', '-q', 'transformers', 'torch', 'torchaudio', 'librosa', 'matplotlib', 'numpy', 'tqdm', 'pandas', 'scipy'], capture_output=True,text=True).stdout[-1500:])
import subprocess,sys; print(subprocess.run([sys.executable,'-m','pip']+['install', '-q', 'tensorflow-hub'], capture_output=True,text=True).stdout[-1500:])
import subprocess,sys; print(subprocess.run([sys.executable,'-m','pip']+['install', '-q', 'git+https://github.com/ninanor/beats_trainer.git'], capture_output=True,text=True).stdout[-1500:])

