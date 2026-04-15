# Parking P3 — Sesión 2026-04-14

## Lo que funciona
- K-turn 4 fases: P0(rev recto) → P1(avance+giro) → P1.5(rev+giro) → P2(rev al gap)
- P1.5 con dos partes: steer_time (rotación) + straight (posicionamiento)
- gapSteer(): corrección activa en P2/DRIVE_IN basada en ld_/rd_
- Trigger nuevo: AMBOS ld_<0.65 && rd_<0.65 → reconoce que está entre los dos carros

## Dato clave de los logs
En MULTIPLES runs, el robot PASA por un punto centrado:
- P1.5 t=0.4: L=0.59, R=0.54 (centrado!)
- P2 t=0.4: L=0.57, R=0.59 (centrado!)
Pero los params no se aplicaban a tiempo y el robot seguía de largo.

## Configuración ganadora (pendiente de probar limpia)
- p0_time=2.0, p1_time=2.0, p15_steer_time=1.5, p15_time=1.5
- post_pass_drive=0.20, k_center=0.5, p2_base_steer=0.0
- pullout_max_time=20.0
- VERIFICAR params con ros2 param get ANTES de probar

## Problema principal resuelto conceptualmente
- Gap=30cm, robot=21cm → 4.5cm por lado
- K-turn open-loop no da precisión suficiente
- Solución: K-turn corto (P1=2.0+P1.5=1.5) + trigger inteligente cuando AMBOS carros visibles
- gapSteer centra el robot entre los dos carros al detectarlos

## Problemas encontrados en la sesión
- P1.5 largo (2.8s) desplaza demasiado lateralmente
- gapSteer con k_center=3.0 sobrecorregía (empujaba al otro carro)
- Velocidad as_*0.4 era demasiado lenta (cambié a as_*0.6)
- Umbrales gapSteer: single=0.50, both=0.80 (en código actual)
- Params se setean en background y a veces no llegan antes del test

## Para mañana
1. ssh al robot, verificar que todos los params están aplicados
2. Probar config ganadora (P1=2.0, P1.5=1.5)
3. Si el trigger "both < 0.65" funciona → el robot se detiene centrado → entra con gapSteer
4. Si falta rotación (diagonal): subir p15_steer_time de 1.5 a 1.8
5. Si offset lateral: ajustar post_pass_drive ±0.05

## Parámetros del robot
- Robot: 21cm ancho × 30cm largo, Ackermann
- LiDAR: 5cm del frente, zonas RIGHT=70-160°, LEFT=200-290°, FRONT=160-200°
- Dead zone (cuerpo): ~290-70° (trasero)
- Carril: 40cm ancho
- Cajón: 30cm ancho × 60cm profundo
- Servo steer=0.85 → R≈78cm turning radius
- approach_speed=0.20, max_speed=0.25
