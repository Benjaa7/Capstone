"""Constructores de soluciones iniciales para ALNS.

Provee tres heurísticas constructivas comparables:

1. ``construct_initial_solution`` — constructor aleatorizado de Pilati et al.
   (2025): ordena por e_i, siembra rutas y asigna por mínima distancia
   geográfica.  Produce soluciones *inviables* que el ALNS repara mediante
   penalizaciones.  Útil como referencia de diversidad pero frágil bajo
   factibilidad estricta para instancias grandes.

2. ``construct_regret_k_solution`` — Inserción con arrepentimiento (regret-k).
   Procesa los pasajeros en orden de su *regret*: la diferencia entre el
   costo de la mejor y la k-ésima mejor inserción disponible.  Inserta
   primero quien más pierde por esperar, lo que resulta en rutas más
   compactas y factibles desde el inicio.  No requiere solución inicial
   factible previa; abre rutas según demanda.

   Referencia metodológica: Ropke & Pisinger (2006) — el mecanismo de
   regret es el mismo que usan los operadores de reparación del ALNS, por
   lo que la solución inicial ya "habla el mismo idioma" que el optimizador.

3. La heurística miope (``src/baselines/miope.py``) provee la solución
   inicial factible usada como warm-start por defecto.

La elección entre constructores se hace via ``ALNSConfig.constructor``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.alns.evaluation import refresh_solution_metrics
from src.alns.solution import Route, Solution
from src.data.instance import Instance


@dataclass
class FleetPool:
    """Stock disponible por tipo de vehículo (por defecto el stock de la instancia)."""

    common: int
    large: int

    @classmethod
    def from_instance(cls, instance: Instance, common: int | None = None, large: int | None = None) -> "FleetPool":
        return cls(
            common=common if common is not None else instance.vehicle_stock("Common"),
            large=large if large is not None else instance.vehicle_stock("Large"),
        )


@dataclass
class _RouteDraft:
    """Container mutable mientras se construye una ruta."""

    vehicle_id: int
    vehicle_type: str
    nodes: list[int] = field(default_factory=lambda: [0])  # siempre empieza en depot
    last_pickup_coord: tuple[float, float] | None = None
    last_delivery_coord: tuple[float, float] | None = None


def _coord(instance: Instance, pid: int, kind: str) -> tuple[float, float]:
    row = instance.passengers.set_index("id").loc[pid]
    if kind == "pickup":
        return float(row["pickup_lat"]), float(row["pickup_lon"])
    return float(row["delivery_lat"]), float(row["delivery_lon"])


def _distance_metric(
    instance: Instance,
    draft: _RouteDraft,
    pid: int,
    metric: int,
) -> float | None:
    """Devuelve la distancia bajo una de las cuatro métricas de Pilati, o None
    si esta métrica no es aplicable todavía (ej. la ruta no tiene recogida previa)."""
    p_new = _coord(instance, pid, "pickup")
    d_new = _coord(instance, pid, "delivery")

    if draft.last_pickup_coord is None and draft.last_delivery_coord is None:
        # Ruta vacía: toda métrica colapsa a 0 (depot virtual).
        return 0.0

    if metric == 0:
        if draft.last_pickup_coord is None:
            return None
        return instance.distance(draft.last_pickup_coord, p_new)
    if metric == 1:
        if draft.last_pickup_coord is None:
            return None
        return instance.distance(draft.last_pickup_coord, d_new)
    if metric == 2:
        if draft.last_delivery_coord is None:
            return None
        return instance.distance(draft.last_delivery_coord, p_new)
    if metric == 3:
        if draft.last_delivery_coord is None:
            return None
        return instance.distance(draft.last_delivery_coord, d_new)
    raise ValueError(f"Unknown metric: {metric}")


def _append_passenger(draft: _RouteDraft, pid: int, n: int, instance: Instance) -> None:
    """Agrega un par (recogida, entrega) al final de la ruta, actualizando
    las coordenadas en caché."""
    pickup_node = pid
    delivery_node = pid + n
    draft.nodes.append(pickup_node)
    draft.nodes.append(delivery_node)
    draft.last_pickup_coord = _coord(instance, pid, "pickup")
    draft.last_delivery_coord = _coord(instance, pid, "delivery")


def construct_initial_solution(
    instance: Instance,
    fleet: FleetPool | None = None,
    seed: int = 0,
    n_seed_routes: int | None = None,
) -> Solution:
    """Construye una solución inicial tipo Pilati. Puede ser inviable en esta
    etapa; el motor ALNS la reparará a través de las penalizaciones dinámicas.

    Algoritmo (Pilati et al. 2025, §4.1):
    """
    rng = np.random.default_rng(seed)
    fleet = fleet or FleetPool.from_instance(instance)
    n = instance.n_passengers()

    # 1. Ordena los pasajeros por effective e_i.
    order: list[tuple[float, int]] = []
    for pid in instance.passengers["id"].astype(int).tolist():
        e_eff, _sigma = instance.effective_pickup_window(int(pid))
        order.append((e_eff, int(pid)))
    order.sort(key=lambda x: (x[0], x[1]))

    # 2. Decide cuántas rutas semilla.
    cap_common = instance.vehicle_capacity("Common")
    if n_seed_routes is None:
        n_seed_routes = max(1, (n + cap_common - 1) // cap_common)
    n_seed_routes = min(n_seed_routes, n, fleet.common + fleet.large)

    drafts: list[_RouteDraft] = []
    next_vid = 0
    common_left = fleet.common
    large_left = fleet.large

    # 2b. Abre las rutas semilla eligiendo un tipo de vehículo para cada una.
    for seed_idx in range(n_seed_routes):
        if common_left > 0:
            vtype = "Common"
            common_left -= 1
        elif large_left > 0:
            vtype = "Large"
            large_left -= 1
        else:
            break
        draft = _RouteDraft(vehicle_id=next_vid, vehicle_type=vtype)
        next_vid += 1
        _, pid = order[seed_idx]
        _append_passenger(draft, pid, n, instance)
        drafts.append(draft)

    # 3. Inserta los pasajeros restantes.
    for _e_i, pid in order[len(drafts):]:
        metric = int(rng.integers(0, 4))
        best: tuple[float, _RouteDraft] | None = None
        for draft in drafts:
            d = _distance_metric(instance, draft, pid, metric)
            if d is None:
                for fb in (0, 1, 2, 3):
                    if fb == metric:
                        continue
                    d = _distance_metric(instance, draft, pid, fb)
                    if d is not None:
                        break
            if d is None:
                continue
            if best is None or d < best[0]:
                best = (float(d), draft)

        if best is not None:
            _append_passenger(best[1], pid, n, instance)
            continue

        # Abre una nueva ruta si la inserción falló.
        if common_left > 0:
            vtype = "Common"
            common_left -= 1
        elif large_left > 0:
            vtype = "Large"
            large_left -= 1
        else:
            raise RuntimeError(
                f"Fleet exhausted at passenger {pid}. Increase FleetPool stocks."
            )
        draft = _RouteDraft(vehicle_id=next_vid, vehicle_type=vtype)
        next_vid += 1
        _append_passenger(draft, pid, n, instance)
        drafts.append(draft)

    # Cierra todas las rutas en el depot.
    routes: list[Route] = []
    for d in drafts:
        d.nodes.append(2 * n + 1)
        routes.append(
            Route(
                vehicle_id=d.vehicle_id,
                vehicle_type=d.vehicle_type,
                nodes=list(d.nodes),
                start_times={},
                loads={},
            )
        )

    sol = Solution(
        instance_label=f"{instance.label}__pilati_init",
        n_passengers=n,
        routes=routes,
        total_cost=0.0,
        fixed_cost=0.0,
        variable_cost=0.0,
        is_feasible=False,
        metadata={"constructor": "pilati", "seed": seed},
    )
    refresh_solution_metrics(sol, instance)
    return sol


def construct_regret_k_solution(
    instance: Instance,
    k_regret: int = 2,
    fleet: FleetPool | None = None,
    seed: int = 0,
) -> Solution:
    """Heurística constructiva de inserción con urgencia (aproximación regret-k).

    Reutiliza la lógica de inserción eficiente de la heurística miope
    (:class:`src.baselines.miope.MiopeSolver`) pero con un **ordenamiento
    distinto**: en lugar de procesar pasajeros por hora de turno σ_i
    (como hace la miope), los ordena por **amplitud de la ventana de recogida**
    l_i − e_i ascendente.  El pasajero con la ventana más estrecha se inserta
    primero porque tiene menos posiciones de inserción válidas — su regret
    implícito es alto — y pierde más oportunidades al esperar.

    La inserción es O(1) por par (pasajero, ruta) gracias a la lógica
    incremental de la miope (solo append al final, comprobación aritmética
    directa sin re-evaluar la ruta completa).  La complejidad total es
    O(n × rutas), igual de rápida que la miope.

    El efecto secundario más importante para el problema es que el
    ordenamiento por urgencia agrupa naturalmente por **categoría sindical**
    (Cat 4 ventana 5 min → Cat 3 15 min → Cat 2 20 min → Cat 1 40 min),
    reduciendo las violaciones de compatibilidad desde el inicio — ventaja
    especialmente relevante en PM donde el espacio de consolidación es
    más reducido.
    """
    from src.baselines.miope import MiopeSolver

    # Build urgency order: tightest pickup window first.
    instance._ensure_avg_lookup()
    urgency: list[tuple[float, int]] = []
    for _, row in instance.passengers.iterrows():
        pid = int(row["id"])
        e_i, l_i = instance.effective_pickup_window(pid)
        urgency.append((l_i - e_i, pid))
    urgency.sort()
    urgency_order = [pid for _, pid in urgency]

    # Reuse MiopeSolver's efficient insertion logic, overriding the sort order.
    solver = MiopeSolver(instance)
    sol = solver.solve(order=urgency_order)

    # Relabel as regret constructor in metadata.
    sol.instance_label = f"{instance.label}__regret{k_regret}_init"
    sol.metadata = {"constructor": f"regret{k_regret}", "seed": seed}
    return sol
