#!/bin/bash
cd /home/flintx/colab/v2/cells
R=./run_v2.sh
$R pre cell_pre.py; $R c04_installs cell_04.py; $R c05_gpu cell_05.py
while kill -0 29082 2>/dev/null; do sleep 3; done; echo "uploads finished $(date +%T)"
$R c02_config v2_02_config.py; tail -8 ../logs/c02_config.log
grep -q "OUT_DIR =" ../logs/c02_config.log || { echo CONFIG_FAILED; exit 1; }
$R A_vggish_meanabs cell_09.py; grep -E "PROCESSING|Peak" ../logs/A_vggish_meanabs.log
$R A2_vggish_l2 cell_11.py; grep -E "PROCESSING|Peak at" ../logs/A2_vggish_l2.log
$R B_beats cell_13.py; grep -E "Processing|Strongest|Detected" ../logs/B_beats.log
$R B2_beats cell_15.py; grep -E "Processing|Strongest" ../logs/B2_beats.log
for s in 0 1 2 3 4; do cat v2_seed.py cell_17.py dump_c.py > C_s$s.py; $R C_seed$s C_s$s.py SEED=$s TAG=C_D1_seed$s; grep "Top overall" ../logs/C_seed$s.log; done
cat v2_seed.py cell_19.py dump_clap.py > C2.py; $R C2_D1 C2.py SEED=0 TAG=C2_D1
for c in D2 IMP D3; do cat v2_c3clip.py v2_seed.py cell_21.py dump_clap.py > C3_$c.py; $R C3_$c C3_$c.py C3=$c SEED=0 TAG=C3_$c; grep "overall max" ../logs/C3_$c.log; done
cat v2_seed.py cell_C4.py dump_clap.py > C4.py; $R C4_PS C4.py SEED=0 TAG=C4_PS; grep "overall max" ../logs/C4_PS.log
echo ALL_DONE $(date +%T)
