# v2 ADDITION (the only change to CLAP behaviour): fix all RNGs before a CLAP cell. ClapFeatureExtractor crops >10 s audio to a random 10 s window via numpy.
import os, random, numpy as np, torch
from transformers import set_seed
SEED = int(os.environ.get('SEED', '0'))
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); set_seed(SEED)
print('SEED set to', SEED)
