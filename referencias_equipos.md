# Equipos de Referencia — Análisis Competitivo

Repos analizados para mejorar el sistema APEX de detección y seguimiento de carril.

## Equipos

### 1. TeamCIIAM (TMR 2021)
- **Repo:** https://github.com/mnegretev/TMR-2021-AutoModelCar/tree/TeamCIIAM/catkin_ws/src
- **Detección:** Canny + Hough Lines + Otsu threshold
- **Control:** PD con modo dual (2 carriles: proporcional, 1 carril: PD)
- **Fortaleza:** Otsu auto-adapta, suavizado temporal 50 frames
- **Debilidad:** Solo detecta rectas, sin anticipación de curvas
- **Adoptamos:** Nada directamente, su enfoque es inferior al nuestro

### 2. dotMEX-CAR (TMR 2021)
- **Repo:** https://github.com/mnegretev/TMR-2021-AutoModelCar/tree/dotMEX-CAR/catkin_ws/src
- **Detección:** Sobel + seeded trace (2 puntos) + umbral fijo=75
- **Control:** PD lateral + heading, ganancias bajas
- **Fortaleza:** FSM de evasión de obstáculos 5 pasos con yaw del IMU
- **Debilidad:** Sin perspectiva bird's eye, sin adaptación a iluminación
- **Adoptamos:** Su FSM de evasión será referencia para nuestra etapa de obstáculos

### 3. Cinves-Puma
- **Repo:** https://github.com/sherlock-gmo/Cinves-Puma/tree/main/cinvespuma_ws/src/control/scripts
- **Detección:** HSV color (rosa) + detección de 2 puntos a distancia fija
- **Control:** Proporcional puro (ky=0.25, kth=0.02) + LQR opcional (Riccati)
- **Fortaleza:** Muy simple, muy robusto. LQR calcula ganancias óptimas automáticamente
- **Debilidad:** Solo 1 línea, sin modelado de curvas, velocidad fija
- **Adoptamos:** Concepto de fallback lineal con 2 puntos cuando RANSAC falla

### 4. Autominy_REAL (Freie Universität Berlin)
- **Repo:** https://github.com/sherlock-gmo/Autominy_REAL/tree/master/autominy_ws/src
- **Detección:** HSV naranja + DBSCAN clustering + RANSAC lineal + 3 carriles
- **Control:** P con gain scheduling por velocidad + LQR opcional
- **Fortaleza:** DBSCAN separa carriles robustamente, EMA α=0.85
- **Debilidad:** Solo rectas, velocidad fija, sin feedforward
- **Adoptamos:** Auto-calibración de lane_width desde histograma

### 5. FU-Berlin base (richrdcm)
- **Repo:** https://github.com/richrdcm/catkin_ws_user/tree/version-3/src
- **Detección:** Haar cascade + Sobel scanline 9px + RANSAC polinomial
- **Control:** Discreto (30°, 90°, 150°)
- **Fortaleza:** Kernel Sobel 9px [-1,-1,-1,0,+1,+2,+1,0,-1] muy robusto, NMS 10px, umbral=10
- **Debilidad:** Control muy básico (3 ángulos fijos)
- **Adoptamos:** Kernel 9px, umbral 2x, NMS 10px — mejora directa a nuestro scanline

## Qué adoptamos de cada uno

| Mejora | Origen | Estado |
|--------|--------|--------|
| Kernel gradient 9px | FU-Berlin base | Implementado |
| Umbral 2x por mitad de fila | FU-Berlin base | Implementado |
| NMS 10px | FU-Berlin base | Implementado |
| Fallback lineal (2 puntos) | Cinves-Puma | Implementado |
| Auto lane_width desde histograma | Autominy_REAL | Implementado |
| Filtro HSV blanco adaptativo | Autominy_REAL + propio | Implementado |
| FSM evasión obstáculos (5 pasos) | dotMEX-CAR | Pendiente (próxima etapa) |
| LQR para ganancias óptimas | Cinves-Puma / Autominy | Pendiente (optimización) |

## Ventajas de APEX sobre todos

1. **Único con feedforward de curvatura** — anticipación activa en curvas
2. **Único con polinomio grado 2** — modela curvas, no solo rectas
3. **Único con web UI de tuning en vivo** — ajuste sin recompilar
4. **Único con velocidad adaptativa** — frena en curvas automáticamente
5. **Único con umbral adaptativo por mitad de fila** — robusto a iluminación desigual
