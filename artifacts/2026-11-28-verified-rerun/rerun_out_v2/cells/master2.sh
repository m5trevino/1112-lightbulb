#!/bin/bash
cd /home/flintx/colab/v2/cells
R=./run_v2.sh
$R B2_beats cell_15.py; grep -E "Processing|Strongest" ../logs/B2_beats.log
for s in 0 1 2 3 4; do cat v2_seed.py cell_17.py dump_c.py > C_s$s.py; $R C_seed$s C_s$s.py SEED=$s TAG=C_D1_seed$s; grep "Top overall" ../logs/C_seed$s.log; done
cat v2_seed.py cell_19.py dump_clap.py > C2.py; $R C2_D1 C2.py SEED=0 TAG=C2_D1
for c in D2 IMP D3; do cat v2_c3clip.py v2_seed.py cell_21.py dump_clap.py > C3_$c.py; $R C3_$c C3_$c.py C3=$c SEED=0 TAG=C3_$c; grep "overall max" ../logs/C3_$c.log; done
cat v2_seed.py cell_C4.py dump_clap.py > C4.py; $R C4_PS C4.py SEED=0 TAG=C4_PS; grep "overall max" ../logs/C4_PS.log
echo ALL_DONE $(date +%T)
