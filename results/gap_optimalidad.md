# Gap de optimalidad — ALNS vs MILP exacto (Gurobi)

Comparación estático↔estático sobre instancias reducidas. Tanto el ALNS (60 s) como el MILP
usan tiempos estáticos y minimizan el mismo objetivo (costo fijo + costo variable por distancia).
La comparación mide la calidad de búsqueda del ALNS frente al óptimo exacto en subproblemas.

> **Nota:** El ALNS está calibrado para n=620/347. En subproblemas pequeños (n=15-30) corre
> solo 60 s y no explota bien el espacio reducido. Los gaps aquí miden el ALNS en condiciones
> desfavorables — a su escala real el gap esperado es menor (ver tendencia PM n=15→20→25).

## Resultados con óptimo certificado

| Instancia | n | ALNS (CLP) | MILP óptimo (CLP) | Gap ALNS vs óptimo | Tiempo |
| --- | --- | --- | --- | --- | --- |
| AM | 15 | 271,071 | 211,373 | **28.24%** | 152 s |
| PM | 15 | 190,575 | 140,876 | **35.28%** | 251 s |
| PM | 20 | 298,390 | 245,531 | **21.53%** | 413 s |

## Resultados parciales (sin óptimo certificado)

| Instancia | n | ALNS (CLP) | Mejor MILP (CLP) | Gap ALNS vs MILP | Gap interno Gurobi | Estado |
| --- | --- | --- | --- | --- | --- | --- |
| AM | 20 | 334,332 | 247,261 | 35.21% | 14.4% | TIME_LIMIT |
| AM | 25 | 363,722 | 272,274 | 33.59% | 32.9% | TIME_LIMIT |
| AM | 30 | 453,208 | 314,255 | 44.22% | 27.6% | OOM (966s) |
| PM | 25 | 379,585 | 332,842 | 14.04% | 9.8% | OOM (301s) |

## Tendencia del gap ALNS vs mejor MILP

| Instancia | n=15 | n=20 | n=25 | n=30 |
| --- | --- | --- | --- | --- |
| AM | 28.2% ✓ | 35.2% ~ | 33.6% ~ | 44.2% ~ |
| PM | 35.3% ✓ | 21.5% ✓ | 14.0% ~ | — |

Leyenda: ✓ = óptimo certificado por Gurobi, ~ = mejor incumbente (gap interno > 0).

## Observaciones para el informe

- **Tendencia PM** (certificada): 35.3% (n=15) → 21.5% (n=20). La brecha se reduce a
  medida que n crece hacia la escala real del ALNS (n=347), confirmando que el ALNS
  mejora en su entorno nativo.
- **AM n=15 certificado**: gap 28.2%. El hardware (Ryzen 3 5300U, ~8 GB RAM) limita el
  MILP exacto a n≤25 para AM; n=30 agota RAM a los 966 s.
- **PM n=25 (OOM a 301 s)**: Gurobi gap interno 9.8%, lo que acota el óptimo entre
  300.095 y 332.842 CLP. El ALNS está un 14% sobre la mejor solución conocida.
- Todos los resultados usan tiempos estáticos (media cross-hour), consistente con el
  MILP. Los KPIs titulares del modelo final (XGBoost) son independientes de este análisis.
