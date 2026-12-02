#!/bin/bash
# Sharded closed-loop LIBERO eval: N policy servers (one or more per GPU) + N docker clients,
# each client running a contiguous task shard against its own server. Then aggregates.
#
#   NAME=int8 SERVER_CMD='.venv/bin/python scripts/serve_int_sim_policy.py --load outputs/int8_ptq/model.pt --port {port}' \
#     scripts/run_parallel_libero_eval.sh
#   NAME=teacher_check SUITE=libero_90 TASKS=0:8 SERVER_CMD='.venv/bin/python scripts/serve_policy.py --env LIBERO --port {port}' \
#     scripts/run_parallel_libero_eval.sh
#
# Env: NAME (required), SERVER_CMD (required; {port} is substituted), SUITE (libero_90),
# TRIALS (2), GPUS ("0 1 2 3"), PER_GPU (1), TASKS ("0:90" -- the range to split), BASE_PORT (8000).
set -euo pipefail
cd "$(dirname "$0")/.."
source ./env.sh
: "${NAME:?}" "${SERVER_CMD:?}"
SUITE=${SUITE:-libero_90}
TRIALS=${TRIALS:-2}
GPUS=${GPUS:-"0 1 2 3"}
PER_GPU=${PER_GPU:-1}
TASKS=${TASKS:-0:90}
BASE_PORT=${BASE_PORT:-8000}
# seconds between server launches (in-server builds peak well above steady-state memory)
STAGGER=${STAGGER:-0}
# client shards per server (the server serializes requests; sim time of one client overlaps the
# other's inference). Use when a GPU cannot hold two servers.
CLIENTS_PER_SERVER=${CLIENTS_PER_SERVER:-1}
OUT=outputs/libero_evals/$NAME
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# JAX otherwise preallocates 75% of the GPU and starves co-located servers.
export XLA_PYTHON_CLIENT_PREALLOCATE=false

slots=()
# round-robin so a STAGGERed launch fills every GPU once before doubling up on any
for _ in $(seq "$PER_GPU"); do for g in $GPUS; do slots+=("$g"); done; done
N=${#slots[@]}
t0=${TASKS%%:*}; t1=${TASKS##*:}
echo "[$(date)] $NAME: $SUITE tasks $t0..$((t1-1)) x$TRIALS over $N servers" | tee "$OUT/run.log"

pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

for i in $(seq 0 $((N-1))); do
  port=$((BASE_PORT+i))
  cmd=${SERVER_CMD//\{port\}/$port}
  CUDA_VISIBLE_DEVICES=${slots[$i]} nohup bash -c "$cmd" > "$OUT/server_$i.log" 2>&1 &
  pids+=($!)
  (( i < N-1 && STAGGER > 0 )) && sleep "$STAGGER"
done

for i in $(seq 0 $((N-1))); do
  port=$((BASE_PORT+i))
  until (echo > /dev/tcp/127.0.0.1/$port) 2>/dev/null; do
    kill -0 "${pids[$i]}" 2>/dev/null || { echo "server $i died; see $OUT/server_$i.log"; exit 1; }
    sleep 5
  done
  echo "[$(date)] server $i ready on :$port (gpu ${slots[$i]})" | tee -a "$OUT/run.log"
done

cpids=()
NC=$((N * CLIENTS_PER_SERVER))
span=$(( (t1 - t0 + NC - 1) / NC ))
for i in $(seq 0 $((NC-1))); do
  s=$((t0 + i*span)); e=$((s + span)); (( e > t1 )) && e=$t1
  (( s >= e )) && continue
  port=$((BASE_PORT + i % N))
  CLIENT_ARGS="--args.task-suite-name $SUITE --args.num-trials-per-task $TRIALS --args.port $port --args.task-start $s --args.task-end $e --args.video-out-path data/libero/videos/$NAME/shard$i"
  docker compose -p "libero_${NAME//[^a-z0-9]/}_$i" -f examples/libero/compose.yml run --rm -T --no-deps \
    -e CLIENT_ARGS="$CLIENT_ARGS" runtime > "$OUT/client_$i.log" 2>&1 &
  cpids+=($!)
  echo "[$(date)] client $i: tasks $s..$((e-1)) -> :$port" | tee -a "$OUT/run.log"
done

fail=0
for p in "${cpids[@]}"; do wait "$p" || fail=1; done
echo "[$(date)] clients done (fail=$fail)" | tee -a "$OUT/run.log"
.venv/bin/python scripts/aggregate_libero_logs.py "$OUT" | tee "$OUT/summary.txt"
