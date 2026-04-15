# Parking P3 — Configuración Validada (2026-04-14)

## Tabla de parámetros por dirección

| Parámetro | CW + Derecha | CCW + Izquierda |
|---|---|---|
| clockwise | true | false |
| scan_right | true | false |
| **turn_steer** | **0.85** | **1.05** |
| **steer_bias** | **0.02** | **-0.09** |
| approach_speed | 0.20 | 0.20 |
| max_speed | 0.25 | 0.25 |
| post_pass_drive | 0.25 | 0.25 |
| scan_dist_min | 0.10 | 0.10 |
| scan_dist_max | 0.60 | 0.60 |
| min_gap | 0.15 | 0.15 |
| gap_confirm_frames | 3 | 3 |
| pause_time | 0.4 | 0.4 |
| pullout_max_time | 8.0 | 8.0 |
| k_center | 0.5 | 0.5 |
| target_depth | 0.12 | 0.12 |

## Notas
- **steer_bias**: se carga automático del launch (ccw_steer_bias=-0.09)
- **turn_steer**: HAY QUE PONERLO MANUAL desde web UI al cambiar a CCW (1.05)
- Todos los demás parámetros son iguales en ambas direcciones
- Algoritmo: 3 fases — P0(2.0s rev recto) → P1(3.0s avance+giro) → P2(rev con car2 tracking)
