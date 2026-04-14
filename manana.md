# Parking P3 — Pendientes

## Lo que funciona (commit 2fcd95c)
- Algoritmo de 3 fases (K-turn) entra al gap
- P0: reversa recto 2.0s
- P1: avance con servo máximo 3.0s a 0.25 m/s (aleja de car1, gira trasero al gap)
- P2: reversa recto al gap con corrección LiDAR de car2
- Car2 se detecta correctamente en zona LEFT (200-290° en convención 0-360)
- El robot ENTRA al gap — este algoritmo es el bueno al 100

## Problema pendiente: entra diagonal
- El frente del robot entra libre pero la parte de atrás pega con car1 (~5cm)
- Entra en diagonal — necesita una maniobra de corrección
- Opciones:
  1. **Corrección en P2**: al entrar, si R < umbral (cerca de car1), contra-steer para enderezar
  2. **Fase P2.5**: avance corto con contra-steer para enderezar, luego reversa final
  3. **Ajustar ángulo P1**: menos servo (0.7 en vez de 0.85) por más tiempo → entrada más recta
  4. **P0 más corto**: menos reversa inicial = menos diagonal

## Datos última prueba exitosa
- P0: car2 260° → 237° (se alinea)
- P1: car2 234° → 289° → desaparece (robot avanzó lo suficiente)
- P2: R=0.58-0.68 (car1 a la derecha), L=999 (izq libre)
- Robot entra al gap pero diagonal, trasero pega car1

## Parámetros actuales
- approach_speed: 0.20 m/s, max_speed: 0.25 m/s
- turn_steer: 0.85 (servo max)
- P0 time: 2.0s, P1 time: 3.0s, P2: reversa a 0.12 m/s
- pullout_max_time: 8.0s
- LiDAR: DenseBoost mode (Standard no funciona en C1)
- Convención ángulos LiDAR: raw -180/+180, convertir a 0-360 con +360 si negativo
- Zonas: RIGHT=70-160°, FRONT=160-200°, LEFT=200-290°
- Robot body en raw scan: ~0.05-0.12m → filtro min 0.20m

## Notas técnicas importantes
- El LiDAR NO ve 360° — el robot bloquea ~290°-70° (trasero)
- El poste del stop sign (1cm) es invisible al LiDAR
- scan_mode DEBE ser DenseBoost para el Slamtec C1
- La cámara muere frecuentemente al reiniciar nodos — siempre kill all + relaunch completo
