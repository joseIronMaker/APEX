# Parking P3 — Config para competencia

## CW + Derecha (FUNCIONA PERFECTO)
- Defaults del launch, sin cambios
- steer_bias=0.02, turn_steer=0.85

## CCW + Izquierda (FUNCIONA — calibrado 2026-04-14)
- **turn_steer=1.05** (compensa asimetría del servo, default 0.85 no alcanza)
- **steer_bias=-0.05** (desplaza robot a la derecha en el carril, centra K-turn en el gap)
- Desde web UI: cambiar Sentido=Antihorario, Detectar=Izquierda, luego ajustar turn_steer=1.05

## Algoritmo (commit 2fcd95c, 3 fases)
- P0: reversa recto 2.0s
- P1: avance + giro 3.0s a max_speed con turn_steer
- P2: reversa con car2 tracking (po_k_steer=0.02)
- DRIVE_IN: reversa recto hasta ambos lados < 0.30

## Para lanzar
Ver `lanzar_parking.md` — pasos 1-8.
En web UI (8085): configurar sentido/lado, ajustar turn_steer si CCW, START.
