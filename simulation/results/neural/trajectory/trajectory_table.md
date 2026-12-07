| Método | Cobertura | ADE | FDE | ADE p95 | recta | curva | 2 líneas | 1 línea | 0 líneas | GPU ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Carril recto (sin red) | 100.0 % | 16.40 | 32.64 | 35.51 | 10.03 | 20.02 | 6.29 | 21.17 | 60.66 | — |
| U-Net v4.1 original + polinomio | 98.6 % | 16.67 | 25.18 | 45.05 | 15.88 | 17.12 | 12.84 | 18.31 | 56.52 | 6.42 |
| U-Net ajustada a sim. + polinomio | 99.0 % | 5.18 | 8.60 | 24.51 | 3.27 | 6.26 | 4.82 | 5.14 | 51.89 | 7.00 |
| CNN desde cero | 100.0 % | 1.73 | 2.72 | 4.06 | 1.51 | 1.86 | 1.02 | 1.94 | 20.28 | 1.76 |
| CNN, codificador U-Net congelado | 100.0 % | 2.57 | 4.21 | 8.31 | 2.19 | 2.79 | 1.42 | 2.94 | 29.80 | 1.71 |
| CNN, codificador U-Net ajustado (propuesta) | 100.0 % | 1.92 | 3.09 | 4.75 | 1.64 | 2.08 | 1.08 | 2.16 | 24.12 | 1.76 |

Muestras de prueba: 4060. Líneas visibles: 2 → 33.5 %, 1 → 66.0 %, 0 → 0.5 %. En curva: 63.8 %.
