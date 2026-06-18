"""Evaluación cruzada (robustez) reutilizable para el reporte de resultados.

Compara, bajo las mismas condiciones, tres escenarios por instancia:
  (A) Plan base (miope)    / tiempos estáticos  → como lo ve un planificador sin TD (factible)
  (B) Plan base (miope)    / tiempos XGBoost    → el plan base ejecutado en condiciones reales
  (C) Plan final (ALNS+TD) / tiempos XGBoost    → nuestro modelo ejecutado en condiciones reales

B−A mide la fragilidad del plan base; B−C mide el valor de robustez del modelo TD.

Observación: el costo (fijo + variable) depende solo de distancias y de la flota, no de los
tiempos de viaje, por lo que es directamente comparable entre el caso base (estático) y el
modelo final (TD). Lo que cambia con el régimen de tiempos es la *factibilidad*.
"""

from __future__ import annotations

from pathlib import Path

from src.alns.solution import Solution
from src.data import Instance
from src.reports.kpis import (
    compliance_breakdown,
    improvement_vs_base,
    solution_kpis,
)


def _warm(inst: Instance) -> None:
    inst._ensure_avg_lookup()
    for _, row in inst.passengers.iterrows():
        inst.effective_pickup_window(int(row["id"]))
    inst._ensure_vehicle_cache()
    _ = inst.solo_passenger_ids


def evaluate_instance(instance_id: str, base_path, td_path) -> dict:
    """Carga el caso base (miope) y el modelo final (ALNS+TD) y calcula KPIs + escenarios A/B/C.

    Hace UNA carga de instancia y UN ``use_xgboost_batch`` por instancia. Devuelve un dict con:
    ``base_kpis``, ``final_kpis`` (bajo tiempos estáticos; el costo es invariante en el tiempo),
    ``improvement``, escenarios ``A``/``B``/``C`` (cada uno un ``compliance_breakdown``) y las
    métricas resumen ``degradation`` y ``saving``. Robusto ante archivos faltantes.
    """
    base_path, td_path = Path(base_path), Path(td_path)
    res: dict = {
        "instance": instance_id,
        "has_base": base_path.exists(),
        "has_td": td_path.exists(),
    }
    if not res["has_base"] and not res["has_td"]:
        return res

    inst = Instance.from_files(instance_id)
    _warm(inst)
    base_sol = Solution.load(base_path) if res["has_base"] else None
    td_sol = Solution.load(td_path) if res["has_td"] else None

    # --- KPIs y cumplimiento bajo tiempos ESTÁTICOS ---
    if base_sol is not None:
        res["base_kpis"] = solution_kpis(base_sol, inst)  # compliance = escenario A
        res["A"] = res["base_kpis"]["compliance"]
    if td_sol is not None:
        res["final_kpis"] = solution_kpis(td_sol, inst)  # costo/flota (invariantes en el tiempo)
    if base_sol is not None and td_sol is not None:
        res["improvement"] = improvement_vs_base(res["base_kpis"], res["final_kpis"])

    # --- Activar XGBoost → cumplimiento en condiciones reales (escenarios B y C) ---
    try:
        inst.use_xgboost_batch(verbose=False)
        res["xgb_ok"] = True
    except Exception as exc:  # noqa: BLE001  (MemoryError u otros)
        res["xgb_ok"] = False
        res["xgb_error"] = f"{type(exc).__name__}: {exc}"

    if res.get("xgb_ok"):
        if base_sol is not None:
            res["B"] = compliance_breakdown(base_sol, inst)
        if td_sol is not None:
            res["C"] = compliance_breakdown(td_sol, inst)
            # El cumplimiento "operacional" del modelo final es bajo su propio régimen
            # de tiempos (XGBoost = escenario C), no bajo tiempos estáticos. El costo de
            # final_kpis es invariante al tiempo (solo distancias), así que se conserva.
            if "final_kpis" in res:
                res["final_kpis"]["compliance"] = res["C"]
        if "A" in res and "B" in res:
            res["degradation"] = (
                res["B"]["routes_any_violation"] - res["A"]["routes_any_violation"]
            )
        if "B" in res and "C" in res:
            n_b = res["B"]["routes_any_violation"]
            n_c = res["C"]["routes_any_violation"]
            res["saving"] = n_b - n_c
            res["saving_pct"] = (100.0 * (n_b - n_c) / n_b) if n_b > 0 else 0.0
    return res
