import os
C3_CLIP = {'D2': CLAP_D2_48K, 'IMP': CLAP_IMP_44K, 'D3': CLAP_D3_44K}[os.environ['C3']]
print('C3 clip ->', C3_CLIP)
