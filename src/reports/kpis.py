"""KPIs de soluciones del TD-HDARP para el reporte de resultados.

Reutiliza el evaluador de rutas (:func:`src.alns.evaluation.evaluate_route`) para
calcular, de forma consistente entre solvers (miope, ALNS), los KPIs que reporta el
informe: costo, flota y la **tasa de cumplimiento de restricciones**.

El cumplimiento se evalúa bajo los tiempos actualmente activos en la instancia
(estáticos o XGBoost, según se haya llamado o no a ``use_xgboost_batch``). Para medir
el cumplimiento "en condiciones reales" se debe activar XGBoost antes de llamar aquí.
"""

from __future__ import annotations

from collections import Counter

from src.alns.evaluation import evaluate_route, refresh_solution_metrics
from src.alns.solution import Solution
from src.data.instance import Instance

# Tipos de violación rastreados por el evaluador (q,r,d,t,u) y sus etiquetas.
CONSTRAINTS = ("q", "r", "d", "t", "u")
CONSTRAINT_LABELS = {
    "q": "capacidad",
    "r": "tiempo en vehículo (ride-time)",
    "d": "espera/adelanto",
    "t": "ventana de tiempo",
    "u": "compatibilidad sindical",
}


def compliance_breakdown(sol: Solution, inst: Instance) -> dict:
    """Tasa de cumplimiento de restricciones de ``sol`` bajo los tiempos activos de ``inst``.

    Devuelve conteos a nivel de ruta y de pasajero, magnitudes agregadas por tipo de
    restricción (q, r, d, t, u) y las tasas de cumplimiento correspondientes. Una ruta
    se considera "limpia" si ``Violations.is_clean()`` (sin ninguna violación dura).
    """
    n = inst.n_passengers()

    routes_with = {c: 0 for c in CONSTRAINTS}
    totals = {c: 0.0 for c in CONSTRAINTS}
    routes_clean = 0
    pax_total = 0
    pax_in_clean = 0
    cost = 0.0

    for route in sol.routes:
        ev = evaluate_route(route, inst)
        cost += ev.cost
        clean = ev.violations.is_clean()
        if clean:
            routes_clean += 1
        for c in CONSTRAINTS:
            val = float(getattr(ev.violations, c))
            totals[c] += val
            if val > 1e-6:
                routes_with[c] += 1
        # Pasajeros = nodos de recogida (1..n) presentes en la ruta.
        n_pax_route = sum(1 for nd in route.nodes if 1 <= nd <= n)
        pax_total += n_pax_route
        if clean:
            pax_in_clean += n_pax_route

    total_routes = len(sol.routes)
    routes_any = total_routes - routes_clean
    return {
        "total_routes": total_routes,
        "routes_clean": routes_clean,
        "routes_any_violation": routes_any,
        "route_compliance_rate": (routes_clean / total_routes) if total_routes else 1.0,
        "per_constraint_routes": routes_with,
        "per_constraint_compliance": {
            c: ((total_routes - routes_with[c]) / total_routes) if total_routes else 1.0
            for c in CONSTRAINTS
        },
        "totals": totals,
        "passenger_total": pax_total,
        "passengers_in_clean_routes": pax_in_clean,
        "passenger_compliance_rate": (pax_in_clean / pax_total) if pax_total else 1.0,
        "eval_cost": cost,
    }


def solution_kpis(sol: Solution, inst: Instance) -> dict:
    """KPIs completos de una solución: costo (recomputado), flota y cumplimiento.

    Recomputa los costos con :func:`refresh_solution_metrics` para no depender de los
    campos serializados (que pudieron calcularse bajo otro régimen de tiempos).
    """
    refresh_solution_metrics(sol, inst)
    by_type = Counter(r.vehicle_type for r in sol.routes)
    comp = compliance_breakdown(sol, inst)
    return {
        "n_passengers": sol.n_passengers,
        "total_cost": float(sol.total_cost),
        "fixed_cost": float(sol.fixed_cost),
        "variable_cost": float(sol.variable_cost),
        "n_vehicles": sol.n_vehicles_used,
        "vehicles_by_type": dict(by_type),
        "is_feasible": bool(sol.is_feasible),
        "compliance": comp,
    }


def improvement_vs_base(base: dict, final: dict) -> dict:
    """Mejora del modelo final respecto del caso base (ambos dicts de :func:`solution_kpis`)."""
    bcost = base["total_cost"]
    fcost = final["total_cost"]
    return {
        "cost_abs": bcost - fcost,
        "cost_pct": ((bcost - fcost) / bcost * 100.0) if bcost else 0.0,
        "vehicles_delta": final["n_vehicles"] - base["n_vehicles"],
        "vehicles_pct": ((base["n_vehicles"] - final["n_vehicles"]) / base["n_vehicles"] * 100.0)
        if base["n_vehicles"] else 0.0,
    }
