# Control neuronal de APEX en simulación

Proyecto final de Control Neuronal (avance de tesis). Todo corre sobre el gemelo
digital de `simulation/` (Gazebo Harmonic + pista TMR 2026), sin el robot físico.

```
cámara ─► vista de pájaro + CLAHE (igual que el robot) ─► CNN de trayectoria ─► política PPO ─► (δ, v)
                                                     10 puntos (x, y) + σ          ▲
Gazebo + modelo de actuadores ──datos──► simulador NARX + geometría de la pista ───┘ entrenamiento
```

| Carpeta | Qué hay |
|---|---|
| `apex_nn/` | `geometry.py` (carriles, errores, etiqueta de trayectoria) y `camera.py` (preprocesamiento del robot, homografía vista de pájaro ↔ piso) |
| `nodes/` | Nodos ROS 2: `actuator_model.py` (retardo 80 ms, servo, motor), `gt_driver.py` (experto con pose real y perturbaciones / excitación), `recorder.py`, `neural_pilot.py` (CNN + controlador en lazo cerrado) |
| `data/` | `collect_all.sh` y los recorridos grabados (no se suben a git) |
| `trajectory_cnn/` | Dataset, CNN (codificador U-Net v4.1 + cabeza de regresión), entrenamiento, referencia U-Net + polinomio, evaluación |
| `narx/` | Simulador neuronal NARX, referencias cinemática y ARX |
| `rl/` | Entorno en lote sobre el NARX, observación/experto compartidos, DAgger + PPO, evaluación |
| `run_experiments.sh` | Reproduce todo: `dataset cnn narx rl gazebo` |
| `gazebo_eval.sh` | Lazo cerrado en Gazebo: controlador actual, CNN+Pure Pursuit, CNN+imitación, CNN+PPO |

## Entorno

```bash
uv venv --python /usr/bin/python3 --system-site-packages ~/.venvs/apex-nn
VIRTUAL_ENV=~/.venvs/apex-nn uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
VIRTUAL_ENV=~/.venvs/apex-nn uv pip uninstall numpy   # usar el numpy 1.26 del sistema (cv2 de ROS)
```

## Reproducir

```bash
cd ~/APEX/simulation && ./build.sh && source apex_sim_ws/install/setup.bash
neural/data/collect_all.sh neural/data/sim_v1 3      # ~2.5 h: 12 recorridos con imágenes + 2 de excitación
neural/run_experiments.sh                            # dataset, CNN, NARX, RL y evaluación en Gazebo
```

Manejar con un controlador en particular:

```bash
ros2 launch apex_gazebo drive.launch.py controller:=ppo   gui:=true            # CNN + PPO
ros2 launch apex_gazebo drive.launch.py controller:=master direction:=cw        # controlador actual
ros2 launch apex_gazebo drive.launch.py controller:=pp traj_source:=gt          # oráculo
```

## Decisiones y supuestos

- **Etiquetas exactas.** La trayectoria es el centro del carril propio a 0.2…1.1 m de arco,
  calculado con la pose real interpolada al instante de la imagen y la geometría de la pista.
  La ventana visible de la vista de pájaro va de 0.57 a 0.77 m.
- **Referencia justa.** El método actual (U-Net + centroides + polinomio) se evalúa con la
  U-Net original y con la U-Net ajustada a las mismas imágenes simuladas (máscaras generadas
  de la geometría).
- **Planta.** Gazebo + `actuator_model.py`. Solo el retardo (80 ms) viene del robot real;
  sesgo y asimetría del servo y constantes de tiempo son nominales.
- **Ruido de percepción en el simulador neuronal.** No es gaussiano: se reproducen segmentos
  de un banco con los errores reales de la CNN en validación (`trajectory_cnn/error_bank.py`),
  condicionados al |e_y| del entorno y reflejados para que coincida el signo. Lejos del centro
  la CNN solo ve una línea y "recentra" su estimación; el banco conserva ese efecto, su
  correlación temporal y las colas pesadas.
- **Compensación de movimiento.** `neural_pilot.py` controla a 20 Hz y lleva la trayectoria de
  la última imagen al marco actual con odometría + giróscopo (`motion_comp:=false` la apaga).

## Trabajo futuro: fusión con datos reales

1. Grabar rosbags en la pista real con el gamepad (imagen, odometría, IMU y comandos) en
   ambos sentidos y a varias velocidades, con maniobras de excitación.
2. Reidentificar el NARX con los encoders y la IMU reales, y los parámetros del modelo de actuadores.
3. Ajustar la CNN con las 5 798 imágenes reales etiquetadas (centro a partir de las máscaras
   con la calibración métrica) junto con las sintéticas.
4. Afinar la política en el NARX real y transferir al Jetson (TensorRT FP16).
