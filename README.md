# TD-HDARP — Ruteo de Profesionales de la Salud

Implementación del **TD-HDARP** (Time-Dependent Heterogeneous Dial-a-Ride Problem) para resolver el problema de ruteo de profesionales de la salud. El sistema combina:

- Un **modelo MILP exacto** (Gurobi) como referencia teórica sobre instancias reducidas.
- Una **metaheurística ALNS** (Adaptive Large Neighborhood Search) con penalizaciones dinámicas, adaptada de Pilati et al. (2025).
- Un **modelo predictivo XGBoost** para estimar tiempos de viaje dependientes de la hora, reemplazando las matrices estáticas del proveedor.

> **Última actualización:** 2026-06-16. Esta versión incorpora **Forward Time Slack (FTS)** en el
> evaluador, **Simulated Annealing** como criterio de aceptación, σ₃ = 0.5, y un nuevo operador
> `ride_time_removal`. AM mejora de +8,5 % a **+15,1 %** con 55 vehículos menos; PM alcanza por
> primera vez **factibilidad estricta** y 0 violaciones en evaluación cruzada. Ver la sección
> [Estado actual del proyecto](#estado-actual-del-proyecto-y-pendientes) para el contexto de continuación.

---

## Conceptos clave (modelo conceptual actual)

- **Caso Base = heurística constructiva miope.** Una asignación *greedy* factible (la que un
  planificador podría obtener sin un optimizador). Es el punto de comparación y el *warm-start*
  del modelo final. Se ejecuta sobre las instancias **completas** (AM=620, PM=347) con tiempos
  estáticos (promedio de matrices del proveedor). Script: `scripts/run_caso_base.py`.
- **Modelo final = ALNS + Time-Dependency (XGBoost).** Itera con `destroy/repair` a partir del
  warm-start miope. Scripts: `scripts/run_alns_td.py` (AM) y `scripts/run_full_pm.py` (PM).
- **Factibilidad estricta.** Por defecto `r_tolerance = 0.0`: una solución solo es incumbente si
  cumple **todas** las restricciones duras (sin la antigua holgura de 3600/300 s). Si no se halla
  una solución 100 % limpia, el motor reporta la **solución de menor violación** (fallback) y marca
  `feasible_found=false` en la metadata.
- **KPIs:** costo total (fijo + variable), nº de vehículos (por tipo), mejora vs caso base, y
  **tasa de cumplimiento de restricciones** (fracción de rutas sin ninguna violación).
- **Evaluación cruzada (robustez):** (A) plan base / tiempos estáticos, (B) plan base / tiempos
  XGBoost, (C) plan final TD / tiempos XGBoost. `B→C` mide el valor de robustez del TD.

> El **ALNS estático** (`run_full_caso_base.py`) era el caso base anterior; **ya no se usa** como
> tal. Se conserva solo como referencia opcional.

---

## Estructura del proyecto

```
src/
├── alns/           Motor ALNS: engine, evaluación, operadores destroy/repair,
│                   solución, y localsearch.py (Or-opt intra-ruta, opcional)
├── baselines/      Heurística miope constructiva (Caso Base y warm-start)
├── data/           Carga de datos, clase Instance, caso base reducido (MILP)
├── milp/           Formulación MILP completa en Gurobi
├── predictive/     Ingeniería de características, entrenamiento y predicción XGBoost
└── reports/        Módulo de reportes: kpis.py, cross_eval.py, render.py

scripts/            Scripts de ejecución y reproducción (ver más abajo)
tests/              Pruebas unitarias (pytest)
results/            Soluciones JSON, metadata, modelo XGBoost y reporte_resultados.{md,txt}
DATOS P5 - Ruteo de profesionales de la salud/   Datos originales entregados por el profe
informe/            Informe LaTeX (chapters/: metodologia, implementacion, resultados, ...)
```

### Scripts principales

| Script | Rol |
|---|---|
| `run_caso_base.py` | **Caso Base** miope sobre AM y PM completas → `results/caso_base_{am,pm}.json` |
| `run_alns_td.py` | **Modelo final** ALNS+TD (AM por defecto; `--instance PM`) |
| `run_full_pm.py` | Modelo final ALNS para PM (estático con `--td` para XGBoost) |
| `cross_evaluate.py` | Evaluación cruzada A/B/C (consola), miope como plan estático |
| `generate_report.py` | Genera `results/reporte_resultados.{md,txt}` con todos los KPIs |
| `run_all.py` | **Orquestador**: corre todo el pipeline en orden |
| `exp_operators.py` | Banco de pruebas A/B de operadores/LS (experimentación) |
| `run_milp_caso_base.py` | MILP Gurobi sobre 30 pax (referencia exacta) |
| `run_miope_caso_base.py` | Miope sobre 30 pax (benchmark del bloque MILP) |
| `run_full_caso_base.py` | *(Opcional/deprecado)* ALNS estático AM — ya no es el caso base |

---

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac
pip install -e ".[dev]"
python -c "import gurobipy as gp; gp.Model(); print('Gurobi OK')"   # requiere licencia
pytest
```

---

## Reproducción de resultados

Ejecutar desde la **raíz** con el entorno activo. Las soluciones ya están serializadas en
`results/`; solo es necesario re-correr para regenerar desde cero.

### Opción A — Pipeline completo (recomendado)

```bash
python scripts/run_all.py --time-limit 3600 --seed 42
```

Corre, en orden: (a) Caso Base miope AM+PM, (b) ALNS+TD AM (1 h), (c) ALNS+TD PM (1 h),
(d) evaluación cruzada, (e) reporte. **Total ≈ 2 h.** Flags útiles: `--skip-base`, `--skip-td`,
`--skip-report`, `--from-pilati` (experimental). Salida en `results/run_all.log`.

### Opción B — Pasos individuales

```bash
# 1. Caso Base (miope, AM + PM)  — segundos
python scripts/run_caso_base.py --instance both

# 2. Modelo final AM (ALNS + TD, 1 h, factibilidad estricta)
python scripts/run_alns_td.py --instance AM --time-limit 3600 --seed 42

# 3. Modelo final PM (ALNS + TD, 1 h)
python scripts/run_full_pm.py --td --time-limit 3600 --seed 42

# 4. Evaluación cruzada (consola)
python scripts/cross_evaluate.py

# 5. Reporte completo (.md y .txt)
python scripts/generate_report.py
```

Flags relevantes del modelo final: `--r-tolerance 0.0` (estricto, default; usar `3600` para el
análisis de sensibilidad), `--from-pilati` (arranque Pilati en vez de warm-start miope; **no
converge de forma fiable** bajo factibilidad estricta).

### Referencia exacta MILP (opcional, requiere Gurobi)

```bash
python scripts/run_miope_caso_base.py --n 30      # benchmark miope 30 pax
python scripts/run_milp_caso_base.py --n 30 --time 600   # bound dual ≈ 180.354 CLP, sin incumbente
```

---

## Resultados actuales (factibilidad estricta, seed=42, 1 h por instancia)

| Instancia | Caso base (miope) | Modelo final (ALNS+TD) | Mejora costo | Flota | Cumplimiento\* |
|---|---|---|---|---|---|
| **AM (620)** | 9.248.656 CLP / 241 veh | 7.852.832 CLP / 186 veh | **+15,1 %** | −55 veh | **100 %** |
| **PM (347)** | 5.126.087 CLP / 125 veh | 5.173.161 CLP / 116 veh | −0,9 % | −9 veh | **100 %** |

- **AM**: ahorro de 1.395.824 CLP y **55 vehículos** (22,8 % de la flota). `feasible_found=true`.
- **PM**: costo sube levemente (−0,9 %) al consolidar flota (−9 veh), pero la solución es ahora
  **estrictamente factible** — algo que no se lograba en la versión anterior — y 0 rutas con
  violaciones en la evaluación cruzada bajo XGBoost.
- **Robustez (cross-eval):** el plan base expone 17 rutas (AM) y 16 (PM) a violaciones bajo tiempos
  reales; el plan TD las elimina en **100 % en ambas instancias**.
- **\*Cumplimiento:** 100 % en ambas instancias (0 rutas con violación). El residuo de ride-time que
  existía en la versión anterior fue eliminado por el **Forward Time Slack** en el evaluador.

El detalle completo se genera en `results/reporte_resultados.md` y `.txt`.

---

## Estado actual del proyecto y pendientes

### Decisiones tomadas (iteración 2026-06-16)
1. **Caso Base = miope** (no ALNS estático). El modelo final arranca desde este warm-start.
2. **Warm-start miope, no Pilati.** El warm-start miope (factible) es robusto; `--from-pilati` queda como opción experimental.
3. **Factibilidad estricta** (`r_tolerance=0.0`) para los resultados principales.
4. **Forward Time Slack (FTS)** implementado en `evaluate_route` (evaluation.py). Elimina el residuo de ride-time del agendamiento ASAP acreditando el slack disponible en ventanas downstream. Ambas instancias logran 100 % de cumplimiento.
5. **Simulated Annealing** (SA) agregado como criterio de aceptación secundario en el motor (`engine.py`): acepta soluciones peores con probabilidad `exp(-Δ/T)`. Ayudó a PM a salir de la fosa local donde antes se estancaba en ~150 s.
6. **σ₃ = 0.5** (antes 0) para evitar colapso de pesos adaptativos a `min_weight=0.05`.
7. **k adaptativo**: cuando `iters_since_improve > t_last/2`, duplica el tamaño de destrucción (hasta 12).
8. **Nuevo operador `ride_time_removal`** en `destroy.py`: ordena pasajeros por exceso individual de ride-time y los remueve para reinserción en mejores posiciones.
9. **Bug corregido**: `instance.py` `use_xgboost_batch` ahora invalida `_solo_cache` y `_eff_pickup_cache` al cargar XGBoost.

### Decisiones tomadas (iteración 2026-06-17)
10. **Nuevo operador `delivery_cluster_removal`** en `destroy.py`: Shaw-style con 60 % de peso en distancia de entrega (hospitales) y 15 % en recogida. Diseñado para PM, donde los pasajeros comparten destinos concentrados. Habilitado permanentemente en `DESTROY_OPERATORS`. Produce +1,06 % de mejora vs miope XGBoost en corrida corta (5.284.187 CLP / 117 veh, 4430 iter); el resultado oficial de PM permanece en 5.173.161 / 116 veh (corrida 2026-06-16 con parámetros k_min=2, k_max=6).
11. **Flag `use_regret_repair`** en `ALNSConfig`: permite habilitar operadores `regret2`/`regret3` para n > 100. Descartado para producción (1566 iter/h vs 4430 con fast repair; sin mejora). Disponible vía `--regret-repair` en `run_full_pm.py`.
12. **Args CLI en `run_full_pm.py`**: `--sa-t-ratio`, `--sa-alpha`, `--k-min`, `--k-max`, `--regret-repair` para experimentación controlada.

### Hallazgos clave
- **Or-opt intra-ruta (descartado):** implementado en `src/alns/localsearch.py`, desactivado por defecto (`local_search=False`). No redujo el residuo ni mejoró costo de forma significativa.
- **Pesos de operadores (resuelto):** con σ₃=0.5 los pesos convergen a ~0.5-0.6 en lugar de colapsar a 0.05. La selección adaptativa permanece activa durante toda la hora.
- **PM (resuelto):** con SA la búsqueda no se estanca. AM alcanza 5.567 iteraciones, PM 4.642 — ambas mantienen incumbentes factibles y los mejoran continuamente.
- **Techo estructural de PM:** el miope PM ya es eficiente (13,6 % rutas solitarias vs 26,6 % en AM; ventana mínima 12,5 min vs 21 min). El ALNS no puede consolidar mucho más sin relajar restricciones. El valor principal en PM es robustez (0 violaciones bajo tiempos XGBoost), no reducción de costo.

### Experimento descartado — constructor Regret-2 / soluciones iniciales diferenciadas por instancia

Se intentó implementar un constructor alternativo basado en **inserción por urgencia** (aproximación a regret-k) para comparar con la miope y eventualmente asignar un constructor distinto a AM y PM. La hipótesis era que ordenar los pasajeros por amplitud de ventana (l_i − e_i) en vez de por σ_i agruparía mejor por categoría sindical y daría al ALNS un mejor punto de partida, especialmente en PM (donde los orígenes —hospitales— están concentrados geográficamente).

**Implementación:** `src/alns/construct.py::construct_regret_k_solution` y flag `--constructor regret2/regret3` en los scripts de ejecución. La primera versión llamaba a `_regret_insertion` de `repair.py` sobre los n pasajeros completos → complejidad O(n² × rutas), inviable para n=620 (~horas). La versión final reutiliza la lógica de inserción eficiente de la miope (`MiopeSolver._try_insert`, O(1) por par) con el ordenamiento por urgencia.

**Resultado empírico (tiempos estáticos, seed=42):**

| Constructor | AM costo inicial | AM rutas | AM factible | PM costo inicial | PM rutas | PM factible |
|---|---|---|---|---|---|---|
| Miope (σ_i) | 9.249.126 CLP | 240 | ✓ | 5.126.087 CLP | 125 | ✓ |
| Regret-2 (urgencia) | 9.528.424 CLP | 280 | ✗ (r=180s) | 5.299.085 CLP | 168 | ✓ |

El constructor por urgencia genera 40-43 rutas más que la miope en ambas instancias. Los pasajeros con ventanas estrechas (Cat 4, W_r=5min) no encuentran rutas compatibles y abren vehículos nuevos, reduciendo la consolidación inicial. Partir con más rutas obliga al ALNS a eliminar más vehículos con el mismo presupuesto de tiempo, lo que hace al miope claramente superior como warm-start. **El miope queda confirmado como constructor para ambas instancias.** El código del constructor regret-2 queda en el repositorio como referencia pero no se usa en los resultados principales.

### Pendiente principal
- **Informe LaTeX — `conclusiones.tex` y tablas de `anexos.tex`:** actualizar con los números definitivos. `resultados.tex` ya fue actualizado (2026-06-17).
- **Re-correr PM con delivery_cluster + parámetros originales (k_min=2, k_max=6):** la corrida de prueba con k_min=4, k_max=10 no superó el resultado de 2026-06-16. Probar con los mismos parámetros del run original para ver si delivery_cluster mejora la solución oficial.

---

## Referencias

- Pilati, F., Tronconi, R., & Doerner, K. F. (2025). Tailored ALNS to optimize real-world logistic services for dependent patients.
- Zhao, J., Poon, M., Zhang, Z., & Gu, R. (2022). Adaptive large neighborhood search for the time-dependent profitable dial-a-ride problem.
- Portell, L., & Lourenço, H. R. (2024). The rich heterogeneous dial-a-ride problem with trip time prediction.
- Detti, P., Papalini, F., & Zabalo Manrique de Lara, G. (2017). A multi-depot dial-a-ride problem with heterogeneous vehicles and compatibility constraints in healthcare.
- Ropke, S., & Pisinger, D. (2006). An adaptive large neighborhood search heuristic for the pickup and delivery problem with time windows.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system.
