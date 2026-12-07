#!/usr/bin/env bash
# Retoma el pipeline después de que se cayó la sesión (2026-12-07). Se lanza con setsid/nohup
# para que sobreviva a otra caída. Log: runs/pipeline.log
set -u
NN=/home/josec/APEX/simulation/neural; cd "$NN"
PY=$HOME/.venvs/apex-nn/bin/python; DATA=$NN/data/sim_v1; RUNS=$NN/runs; RES=$NN/../results/neural
log() { echo "$(date +%T) $*"; }

# Gazebo fase 1: no necesita la política (pp, master a 0.40 y ablación sin actuadores)
( ./gazebo_eval.sh "$RES/gazebo" 3 '^(pp_|master)' > "$RES/gazebo_eval_1.log" 2>&1; log "gazebo fase 1 lista" ) &
G1=$!

# NARX en paralelo con la CNN
( $PY narx/train_narx.py --data "$DATA" --out "$RUNS/narx" > "$RUNS/narx.log" 2>&1; log "NARX listo (código $?)" ) &
NX=$!

log "CNN desde cero"
$PY trajectory_cnn/train.py --data "$DATA" --variant scratch --out "$RUNS/traj_scratch" --epochs 30 > "$RUNS/traj_scratch.log" 2>&1
log "U-Net ajustada a simulación"
$PY trajectory_cnn/finetune_unet_sim.py --data "$DATA" --out "$RUNS/unet_sim" > "$RUNS/unet_sim.log" 2>&1
log "evaluación de trayectoria"
$PY trajectory_cnn/eval_traj.py --data "$DATA" --runs "$RUNS" --out "$RES/trajectory" > "$RUNS/eval_traj.log" 2>&1
log "esperando NARX"
wait $NX
log "RL (banco de errores + DAgger + PPO + evaluación)"
./run_experiments.sh rl > "$RUNS/rl_stage.log" 2>&1
log "RL listo (código $?)"
wait $G1
log "gazebo fase 2"
./gazebo_eval.sh "$RES/gazebo" 3 > "$RES/gazebo_eval_2.log" 2>&1
log "todo listo"
