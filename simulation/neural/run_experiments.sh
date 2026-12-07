#!/usr/bin/env bash
# run_experiments.sh [etapa...] — reproduce todos los experimentos del artículo.
#   etapas: dataset cnn narx rl gazebo   (sin argumentos: todas, en orden)
# Requiere los recorridos grabados en data/sim_v1 (data/collect_all.sh data/sim_v1 3).
set -euo pipefail
NN=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/.venvs/apex-nn/bin/python}
DATA=$NN/data/sim_v1
RUNS=$NN/runs
RES=$NN/../results/neural
mkdir -p "$RUNS" "$RES"
STAGES=${*:-dataset cnn narx rl gazebo}

for st in $STAGES; do case $st in
dataset)
  $PY "$NN/trajectory_cnn/build_dataset.py" --root "$DATA" --prefix tr_ --out "$DATA/train.npz" --stride 2
  $PY "$NN/trajectory_cnn/build_dataset.py" --root "$DATA" --prefix te_ --out "$DATA/test.npz" --stride 2 ;;
cnn)
  for v in finetune frozen scratch; do
    $PY "$NN/trajectory_cnn/train.py" --data "$DATA" --variant $v --out "$RUNS/traj_$v" --epochs 30 | tee "$RUNS/traj_$v.log"
  done
  $PY "$NN/trajectory_cnn/finetune_unet_sim.py" --data "$DATA" --out "$RUNS/unet_sim" | tee "$RUNS/unet_sim.log"
  $PY "$NN/trajectory_cnn/eval_traj.py" --data "$DATA" --runs "$RUNS" --out "$RES/trajectory" ;;
narx)
  $PY "$NN/narx/train_narx.py" --data "$DATA" --out "$RUNS/narx" | tee "$RUNS/narx.log" ;;
rl)
  # ruido de percepción: banco de errores de la CNN en validación (condicionado al estado)
  BANK=$RUNS/traj_finetune/err_bank_val.npz
  [ -f "$BANK" ] || $PY "$NN/trajectory_cnn/error_bank.py" --data "$DATA" --model "$RUNS/traj_finetune/best.pt" --out "$BANK"
  NOISE=$(cat "$RES/trajectory/obs_noise.txt" 2>/dev/null || echo "0.015 0.03 0.005")
  $PY "$NN/rl/train_rl.py" --narx "$RUNS/narx/narx.pt" --out "$RUNS/rl" --obs_noise $NOISE --err_bank "$BANK" | tee "$RUNS/rl.log" ;;
gazebo)
  "$NN/gazebo_eval.sh" "$RES/gazebo" ;;
*) echo "etapa desconocida: $st"; exit 1 ;;
esac; done
