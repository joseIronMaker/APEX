#!/usr/bin/env bash
# gazebo_eval.sh OUT [JOBS] [FILTRO] — evaluación en lazo cerrado en Gazebo (una vuelta por
# corrida, carril derecho), todos los controladores sobre la misma planta (Gazebo + actuadores).
# FILTRO: regex sobre el nombre de la corrida (p. ej. '^master_'); las corridas con
# summary.json se saltan, así que se puede correr por partes.
set -u
OUT=${1:?OUT}; JOBS=${2:-3}; FILTER=${3:-.}
NN=$(cd "$(dirname "$0")" && pwd)
SIM=$(cd "$NN/.." && pwd)
mkdir -p "$OUT"
# nombre controlador trayectoria sentido v_max [argumentos extra de drive.launch]
cat > "$OUT/plan.txt" <<'PLAN'
master_ccw_v0.25   master cnn ccw 0.25
master_cw_v0.25    master cnn cw  0.25
master_ccw_v0.40   master cnn ccw 0.40
master_cw_v0.40    master cnn cw  0.40
pp_ccw_v0.25       pp  cnn ccw 0.25
pp_cw_v0.25        pp  cnn cw  0.25
pp_ccw_v0.40       pp  cnn ccw 0.40
pp_cw_v0.40        pp  cnn cw  0.40
bc_ccw_v0.25       bc  cnn ccw 0.25
bc_cw_v0.25        bc  cnn cw  0.25
bc_ccw_v0.40       bc  cnn ccw 0.40
bc_cw_v0.40        bc  cnn cw  0.40
ppo_ccw_v0.25      ppo cnn ccw 0.25
ppo_cw_v0.25       ppo cnn cw  0.25
ppo_ccw_v0.40      ppo cnn ccw 0.40
ppo_cw_v0.40       ppo cnn cw  0.40
ppogt_ccw_v0.25    ppo gt  ccw 0.25
ppogt_cw_v0.25     ppo gt  cw  0.25
master_ideal_ccw_v0.25  master cnn ccw 0.25 actuator:=false
master_ideal_cw_v0.25   master cnn cw  0.25 actuator:=false
PLAN
run() {
  read -r name ctrl src dir v extra <<<"$1"
  [ -f "$OUT/$name/summary.json" ] && { echo "skip $name"; return; }
  source /opt/ros/jazzy/setup.bash; source "$SIM/apex_sim_ws/install/setup.bash"
  # dominio ROS único por corrida (línea del plan) y dentro de 0–101; un hash del nombre
  # colisionaba y mezclaba cámara, odometría y comandos de dos simulaciones simultáneas
  idx=$(grep -v '^\s*$' "$OUT/plan.txt" | grep -n "^$name " | cut -d: -f1)
  export GZ_PARTITION=ev_$name ROS_DOMAIN_ID=$((10 + idx))
  s0=33.5; [ "$dir" = cw ] && s0=35.5
  # tiempo límite: ~4 veces la vuelta a la velocidad pedida, en tiempo real (RTF ≈ 0.3)
  lim=$(python3 -c "print(int(60/$v/0.3*1.6 + 120))")
  timeout -s INT -k 40 "$lim" ros2 launch apex_gazebo drive.launch.py controller:=$ctrl traj_source:=$src \
    direction:=$dir lane:=right start_s:=$s0 v_max:=$v laps:=1 stop_on_exit:=true output_dir:="$OUT/$name" label:=$name ${extra:-} \
    > "$OUT/$name.log" 2>&1
  echo "$(date +%T) $name: $(python3 -c "import json;s=json.load(open('$OUT/$name/summary.json'));print('vueltas',s['laps_completed'],'e_y RMS %.1f cm, máx %.1f, salidas %d/%d, %.0f s'%(100*s['ey_rms'],100*s['ey_max'],s['partial_exits'],s['total_exits'],s['time_s']))" 2>/dev/null || echo 'sin resumen')"
}
export -f run; export OUT SIM
grep -v '^\s*$' "$OUT/plan.txt" | grep -E "$FILTER" | xargs -d '\n' -P "$JOBS" -I{} bash -c 'run "{}"'
echo listo
