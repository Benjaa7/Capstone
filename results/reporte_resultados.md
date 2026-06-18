# Reporte de Resultados — TD-HDARP

Generado: 2026-06-17 (números de corridas 2026-06-16; tablas tex actualizadas en misma fecha)

**Configuración del modelo final:** factibilidad estricta (r_tol=0.0 s), seed=—, límite de tiempo=— s.

## Resumen ejecutivo

| Instancia | Caso base (CLP) | Modelo final (CLP) | Mejora costo | Veh. base→final | Cumpl. final (real) |
| --- | --- | --- | --- | --- | --- |
| AM (620 pax) | 9,248,656 | 7,852,832 | 15.1% | 241→186 | 100.0% |
| PM (347 pax) | 5,126,087 | 5,173,161 | -0.9% | 125→116 | 100.0% |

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
| Costo total (CLP) | 7,852,832 |
|   Costo fijo (flota) | 409,200 |
|   Costo variable (distancia) | 7,443,632 |
| Vehículos utilizados | 186 (Common: 186) |
| Cumplimiento de restricciones (rutas) | 100.0% (186/186) |
| Cumplimiento de restricciones (pasajeros) | 100.0% |
| Iteraciones ALNS | 5567 |
| Tiempo de cómputo (s) | 3,601 |
| Mejora de costo vs caso base | 15.1%  (1,395,824 CLP) |
| Reducción de flota vs caso base | 55 vehículos (22.8%) |
| Factibilidad | estricta |

### Evaluación cruzada — robustez bajo tiempos reales (XGBoost)

| Escenario | Costo (CLP) | Rutas c/ violación | % |
| --- | --- | --- | --- |
| (A) Base (miope) / tiempos estáticos | 9,248,656 | 0 / 241 | 0.0% |
| (B) Base (miope) / tiempos XGBoost | 9,248,656 | 17 / 241 | 7.1% |
| (C) Final (ALNS+TD) / tiempos XGBoost | 7,852,832 | 0 / 186 | 0.0% |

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
| Costo total (CLP) | 5,173,161 |
|   Costo fijo (flota) | 255,200 |
|   Costo variable (distancia) | 4,917,961 |
| Vehículos utilizados | 116 (Common: 116) |
| Cumplimiento de restricciones (rutas) | 100.0% (116/116) |
| Cumplimiento de restricciones (pasajeros) | 100.0% |
| Iteraciones ALNS | 4642 |
| Tiempo de cómputo (s) | 3,602 |
| Mejora de costo vs caso base | -0.9%  (-47,074 CLP) |
| Reducción de flota vs caso base | 9 vehículos (7.2%) |
| Factibilidad | estricta |

### Evaluación cruzada — robustez bajo tiempos reales (XGBoost)

| Escenario | Costo (CLP) | Rutas c/ violación | % |
| --- | --- | --- | --- |
| (A) Base (miope) / tiempos estáticos | 5,126,087 | 0 / 125 | 0.0% |
| (B) Base (miope) / tiempos XGBoost | 5,126,087 | 16 / 125 | 12.8% |
| (C) Final (ALNS+TD) / tiempos XGBoost | 5,173,161 | 0 / 116 | 0.0% |

**Desglose de violaciones bajo tiempos XGBoost (magnitud total; entre paréntesis: nº de rutas afectadas):**

| Escenario | q (uds) | r (s) | d (s) | t (s) | u (pares) |
| --- | --- | --- | --- | --- | --- |
| (B) Base / XGBoost | 0 (0) | 0 (0) | 0 (0) | 2,083 (16) | 0 (0) |
| (C) Final / XGBoost | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |

- Rutas del plan base que se vuelven infactibles al pasar a tiempos reales: +16.
- Robustez del modelo TD: 16 rutas infactibles menos que el plan base bajo tiempos reales (100.0% de reducción).

## Experimentos adicionales PM (2026-06-17)

Tras los resultados oficiales se investigó cómo mejorar la instancia PM (mejora modesta vs AM +15,1 %).
Diagnóstico: el miope PM ya es eficiente (13,6 % rutas solitarias vs 26,6 % AM; ventana mínima 12,5 min vs 21 min AM).

| Experimento | Config | Resultado |
|---|---|---|
| Regret repair (regret2/regret3 para n>100) | k_min=2, k_max=5, 1h | 0 % mejora, 1566 iter — descartado |
| **delivery_cluster_removal** (nuevo operador) | k_min=4, k_max=10, 1h | **+1,06 % vs XGBoost miope** (5.284.187 / 117 veh, 4430 iter) |

El operador `delivery_cluster_removal` (Shaw con 60 % peso en distancia de entrega) está habilitado permanentemente. La corrida de prueba usó k_min=4, k_max=10; el resultado oficial (5.173.161/116 veh) proviene de la corrida original con k_min=2, k_max=6.

## Notas metodológicas

- Caso base = heurística constructiva miope (greedy factible bajo tiempos estáticos del proveedor); es la solución que un planificador podría obtener sin un optimizador.
- Modelo final = ALNS con tiempos dependientes (XGBoost), partiendo de la heurística miope como warm-start (solución inicial factible).
- Tasa de cumplimiento de restricciones = fracción de rutas que satisfacen TODAS las restricciones duras (capacidad q, ride-time r, espera/adelanto d, ventana t, sindical u).
- El costo (fijo + variable por distancia) no depende de los tiempos de viaje, por lo que el costo del caso base y del modelo final son directamente comparables.
- Escenarios cruzados: (A) plan base / tiempos estáticos; (B) plan base / tiempos XGBoost (condiciones reales); (C) plan final TD / tiempos XGBoost. B−C mide el valor de robustez del TD.
