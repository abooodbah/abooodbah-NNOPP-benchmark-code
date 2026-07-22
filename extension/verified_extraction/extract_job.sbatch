#!/bin/bash
#SBATCH -J nnopp-extract
#SBATCH -o nnopp-extract.%j.out
#SBATCH -e nnopp-extract.%j.err
#SBATCH -p spr
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=112
#SBATCH -t 03:00:00

set -x
E=$SCRATCH/nnopp-evc
M=$SCRATCH/nnopp-llm
cd $E

LS=$(find $M/llama -name llama-server -type f 2>/dev/null | head -1)
if [ -z "$LS" ]; then
  rm -rf $M/llama && mkdir -p $M/llama && tar -xzf $M/llama-cpu.tar.gz -C $M/llama
  LS=$(find $M/llama -name llama-server -type f | head -1)
fi
[ -z "$LS" ] && { echo NO_SERVER_BIN; exit 1; }
export LD_LIBRARY_PATH=$(dirname $LS):$LD_LIBRARY_PATH
$LS --version || { echo BIN_INCOMPAT; exit 1; }

nohup $LS -m $M/gpt-oss-20b-MXFP4.gguf -c 16384 -t 100 --port 8080 --jinja \
  --temp 0 > $E/server.log 2>&1 &
SVPID=$!

for i in $(seq 1 60); do
  sleep 5
  curl -s http://127.0.0.1:8080/health | grep -q '"ok"\|"status":"ok"' && break
done
curl -s http://127.0.0.1:8080/health || { echo SERVER_DEAD; tail -20 $E/server.log; exit 1; }

python3 run_extract.py --cards truth_cards --out gt_results.jsonl \
  --base-url http://127.0.0.1:8080/v1 --model gpt-oss-20b
python3 run_extract.py --cards cards_aux cards_focal --out corpus_results.jsonl \
  --base-url http://127.0.0.1:8080/v1 --model gpt-oss-20b

kill $SVPID
echo EXTRACT_COMPLETE
