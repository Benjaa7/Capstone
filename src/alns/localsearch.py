"""Búsqueda local intra-ruta (Or-opt) para el ALNS.

Inspirada en el híbrido ALNS+LS de Zhao et al. (2022): tras cada paso
destroy--repair, se intenta mejorar cada ruta reubicando pares recogida--entrega
*dentro de la misma ruta*. Esto ataca directamente el residuo de tiempo en
vehículo (ride-time) causado por el agendamiento ASAP del evaluador —que cuenta
la espera a bordo como tiempo de viaje— reordenando las paradas para acercar cada
recogida a su entrega.

Reutiliza los ayudantes de inserción de ``src.alns.repair`` para mantener una
única lógica de inserción/evaluación.
"""

from __future__ import annotations

from src.alns.evaluation import WeightTracker, evaluate_route
from src.alns.repair import _insert_into_route, _try_insertion_in_route
from src.alns.solution import Route, Solution
from src.data.instance import Instance


def _strip_pid(route: Route, pid: int, n: int) -> Route:
    """Devuelve una copia de ``route`` sin el par (recogida, entrega) de ``pid``."""
    nodes = [nd for nd in route.nodes if nd != pid and nd != pid + n]
    return Route(route.vehicle_id, route.vehicle_type, nodes, {}, {})


def _route_key(route: Route, instance: Instance) -> tuple[float, float]:
    """Clave lexicográfica de calidad de ruta: (suma de violaciones, costo).
    Prioriza reducir violaciones (factibilidad) y, a igualdad, menor costo."""
    ev = evaluate_route(route, instance)
    v = ev.violations
    return (v.q + v.r + v.d + v.t + v.u, ev.cost)


def or_opt_route(
    route: Route,
    n: int,
    instance: Instance,
    weights: WeightTracker,
    max_passes: int = 2,
) -> Route:
    """Mejora una sola ruta reubicando cada par recogida--entrega a su mejor
    posición dentro de la misma ruta. Acepta el movimiento si reduce la clave
    lexicográfica (violaciones, costo): primero factibilidad, luego costo."""
    best = route
    best_key = _route_key(best, instance)

    for _ in range(max_passes):
        improved = False
        passengers = [nd for nd in best.nodes if 1 <= nd <= n]
        for pid in passengers:
            stripped = _strip_pid(best, pid, n)
            placement = _try_insertion_in_route(stripped, pid, n, instance, weights)
            if placement is None:
                continue
            _nv, _inc, p_pos, d_pos = placement
            cand = _insert_into_route(stripped, pid, p_pos, d_pos, n)
            cand_key = _route_key(cand, instance)
            if cand_key < best_key:  # menos violaciones, o igual y menor costo
                best = cand
                best_key = cand_key
                improved = True
        if not improved:
            break
    return best


def local_search(
    sol: Solution,
    instance: Instance,
    weights: WeightTracker,
    only_violated: bool = True,
    max_routes: int = 60,
) -> Solution:
    """Aplica Or-opt intra-ruta a las rutas de la solución.

    Por defecto solo optimiza las rutas que presentan alguna violación
    (``only_violated``), lo que es barato y ataca el residuo de factibilidad.
    ``max_routes`` acota el número de rutas procesadas por llamada para no
    degradar el tiempo por iteración en instancias grandes.
    """
    n = sol.n_passengers
    new_routes: list[Route] = []
    changed = False
    budget = max_routes

    for route in sol.routes:
        npax = sum(1 for nd in route.nodes if 1 <= nd <= n)
        if npax < 2 or budget <= 0:
            new_routes.append(route)
            continue
        if only_violated:
            ev = evaluate_route(route, instance)
            if ev.violations.is_clean():
                new_routes.append(route)
                continue
        improved = or_opt_route(route, n, instance, weights)
        budget -= 1
        if improved is not route and improved.nodes != route.nodes:
            changed = True
        new_routes.append(improved)

    if not changed:
        return sol
    return Solution(
        instance_label=sol.instance_label,
        n_passengers=n,
        routes=new_routes,
        total_cost=sol.total_cost,
        fixed_cost=sol.fixed_cost,
        variable_cost=sol.variable_cost,
        is_feasible=False,
        metadata=dict(sol.metadata),
    )
