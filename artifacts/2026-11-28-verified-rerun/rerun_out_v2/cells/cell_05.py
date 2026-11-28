# NEW: GPU check (no model is run here)
import torch, subprocess, shutil
print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
else:
    print('NO CUDA GPU VISIBLE.')
if shutil.which('nvidia-smi'):
    print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout)
try:
    import tensorflow as tf
    print('TF GPUs (VGGish runs on TF):', tf.config.list_physical_devices('GPU'))
except Exception as e:
    print('tensorflow import problem:', repr(e))
if REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError('REQUIRE_GPU is True and no CUDA GPU is visible. In Colab pick Runtime > Change runtime type > T4 GPU (or connect to a local runtime that has an NVIDIA GPU).')

