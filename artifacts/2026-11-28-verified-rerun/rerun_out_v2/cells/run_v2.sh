#!/bin/bash
# usage: run_v2.sh LOGNAME file.py [KEY=VAL ...]
source /home/flintx/colab/3.14.7/bin/activate
cd /home/flintx/colab/v2/cells
mkdir -p ../logs
name=$1; f=$2; shift 2
envs=(); for e in "$@"; do envs+=(--env "$e"); done
for try in 1 2 3; do
  echo "=== START $name ($f $*) try$try $(date +%T)"
  timeout 1700 colab exec -s turbo-t4 --timeout 1500 "${envs[@]}" -f $f > ../logs/$name.log 2>&1 < /dev/null
  rc=$?
  echo "=== END $name rc=$rc $(date +%T)"
  grep -qE "Connection was lost|ConnectionError|NameResolution" ../logs/$name.log || break
  sleep 5
done
