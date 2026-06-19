# Reporte de Resultados — TD-HDARP

Generado: 2026-06-19

**Configuración del modelo final:** factibilidad estricta (r_tol=0.0 s), seed=—, límite de tiempo=— s.

## Resumen ejecutivo

| Instancia | Caso base (CLP) | Modelo final (CLP) | Mejora costo | Veh. base→final | Cumpl. final (real) |
| --- | --- | --- | --- | --- | --- |
| AM (620 pax) | 9,248,656 | 7,826,058 | 15.4% | 241→181 | 100.0% |
| PM (347 pax) | 5,126,087 | 3,903,304 | 23.9% | 125→103 | 100.0% |

## Instancia AM (620 pax)

### Caso base — heurística constructiva miope

| Métrica | Valor |
| --- | --- |
| Costo total (CLP) | 9,248,656 |
|   Costo fijo (flota) | 530,200 |
|   Costo variable (distancia) | 8,718,456 |
| Vehículos utilizados | 241 (Common: 241) |
| Cumplimiento de restricciones (rutas) | 100.0% (241/241) |
| Cumplimiento de restricciones (pasajeros) | 100.0% |

### Modelo final — ALNS + Time-Dependency (XGBoost)

| Métrica | Valor |
| --- | --- |
| Costo total (CLP) | 7,826,058 |
|   Costo fijo (flota) | 398,200 |
|   Costo variable (distancia) | 7,427,858 |
| Vehículos utilizados | 181 (Common: 181) |
| Cumplimiento de restricciones (rutas) | 100.0% (181/181) |
| Cumplimiento de restricciones (pasajeros) | 100.0% |
| Iteraciones ALNS | 4541 |
| Tiempo de cómputo (s) | 3,603 |
| Mejora de costo vs caso base | 15.4%  (1,422,598 CLP) |
| Reducción de flota vs caso base | 60 vehículos (24.9%) |
| Factibilidad | estricta |

### Evaluación cruzada — robustez bajo tiempos reales (XGBoost)

| Escenario | Costo (CLP) | Rutas c/ violación | % |
| --- | --- | --- | --- |
| (A) Base (miope) / tiempos estáticos | 9,248,656 | 0 / 241 | 0.0% |
| (B) Base (miope) / tiempos XGBoost | 9,248,656 | 17 / 241 | 7.1% |
| (C) Final (ALNS+TD) / tiempos XGBoost | 7,826,058 | 0 / 181 | 0.0% |

**Desglose de violaciones bajo tiempos XGBoost (magnitud total; entre paréntesis: nº de rutas afectadas):**

| Escenario | q (uds) | r (s) | d (s) | t (s) | u (pares) |
| --- | --- | --- | --- | --- | --- |
| (B) Base / XGBoost | 0 (0) | 0 (0) | 0 (0) | 1,279 (17) | 0 (0) |
| (C) Final / XGBoost | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |

- Rutas del plan base que se vuelven infactibles al pasar a tiempos reales: +17.
- Robustez del modelo TD: 17 rutas infactibles menos que el plan base bajo tiempos reales (100.0% de reducción).

## Instancia PM (347 pax)

### Caso base — heurística constructiva miope

| Métrica | Valor |
| --- | --- |
| Costo total (CLP) | 5,126,087 |
|   Costo fijo (flota) | 275,000 |
|   Costo variable (distancia) | 4,851,087 |
| Vehículos utilizados | 125 (Common: 125) |
| Cumplimiento de restricciones (rutas) | 100.0% (125/125) |
| Cumplimiento de restricciones (pasajeros) | 100.0% |

### Modelo final — ALNS + Time-Dependency (XGBoost)

| Métrica | Valor |
| --- | --- |
| Costo total (CLP) | 3,903,304 |
|   Costo fijo (flota) | 226,600 |
|   Costo variable (distancia) | 3,676,704 |
| Vehículos utilizados | 103 (Common: 103) |
| Cumplimiento de restricciones (rutas) | 100.0% (103/103) |
| Cumplimiento de restricciones (pasajeros) | 100.0% |
| Iteraciones ALNS | 6336 |
| Tiempo de cómputo (s) | 3,601 |
| Mejora de costo vs caso base | 23.9%  (1,222,783 CLP) |
| Reducción de flota vs caso base | 22 vehículos (17.6%) |
| Factibilidad | estricta |

### Evaluación cruzada — robustez bajo tiempos reales (XGBoost)

| Escenario | Costo (CLP) | Rutas c/ violación | % |
| --- | --- | --- | --- |
| (A) Base (miope) / tiempos estáticos | 5,126,087 | 0 / 125 | 0.0% |
| (B) Base (miope) / tiempos XGBoost | 5,126,087 | 16 / 125 | 12.8% |
| (C) Final (ALNS+TD) / tiempos XGBoost | 3,903,304 | 0 / 103 | 0.0% |

**Desglose de violaciones bajo tiempos XGBoost (magnitud total; entre paréntesis: nº de rutas afectadas):**

| Escenario | q (uds) | r (s) | d (s) | t (s) | u (pares) |
| --- | --- | --- | --- | --- | --- |
| (B) Base / XGBoost | 0 (0) | 0 (0) | 0 (0) | 2,083 (16) | 0 (0) |
| (C) Final / XGBoost | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |

- Rutas del plan base que se vuelven infactibles al pasar a tiempos reales: +16.
- Robustez del modelo TD: 16 rutas infactibles menos que el plan base bajo tiempos reales (100.0% de reducción).

## Notas metodológicas

- Caso base = heurística constructiva miope (greedy factible bajo tiempos estáticos del proveedor); es la solución que un planificador podría obtener sin un optimizador.
- Modelo final = ALNS con tiempos dependientes (XGBoost), partiendo del constructor aleatorizado de Pilati y reparando la infactibilidad vía penalizaciones dinámicas.
- Tasa de cumplimiento de restricciones = fracción de rutas que satisfacen TODAS las restricciones duras (capacidad q, ride-time r, espera/adelanto d, ventana t, sindical u).
- El costo (fijo + variable por distancia) no depende de los tiempos de viaje, por lo que el costo del caso base y del modelo final son directamente comparables.
- Escenarios cruzados: (A) plan base / tiempos estáticos; (B) plan base / tiempos XGBoost (condiciones reales); (C) plan final TD / tiempos XGBoost. B−C mide el valor de robustez del TD.
