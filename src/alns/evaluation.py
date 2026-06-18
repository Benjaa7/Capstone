"""Función de evaluación ALNS con pesos de penalización dinámicos.

Implementa la formulación de Pilati et al. (2025), extendida con el
término de violación de categoría sindical que adaptamos para este proyecto (ver
``informe/chapters/metodologia.tex`` Sección 4.5):

    f(s) = c(s) + α·q(s) + β·r(s) + γ·d(s) + ε·t(s) + φ·u(s)

Las cinco magnitudes de violación son:

* ``q(s)``: exceso total de capacidad (unidades) sumado sobre todas las rutas.
* ``r(s)``: exceso total de tiempo de viaje (segundos) sobre ``M_{r_i}``.
* ``d(s)``: exceso total de anticipación (segundos) sobre ``W_{r_i}`` (convención AM).
* ``t(s)``: violación total de ventana horaria (segundos) en cualquier nodo.
* ``u(s)``: número de pares de categorías sindicales no permitidas entre vehículos.

Los pesos comienzan en 1 y se multiplican por ``δ ~ U(δ_lo, δ_hi)`` si la
violación correspondiente es distinta de cero en el candidato, o se dividen
en caso contrario. Una solución es elegible como incumbente solo cuando
``Violations.is_clean()`` (es decir, ``f(s) = c(s)``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from src.alns.solution import Route, Solution

if TYPE_CHECKING:
    from src.data.instance import Instance


# ---------------------------------------------------------------------------
# Violaciones
# ---------------------------------------------------------------------------
@dataclass
class Violations:
    q: float = 0.0  # exceso de capacidad (unidades)
    r: float = 0.0  # exceso de tiempo de viaje (s)
    d: float = 0.0  # exceso de anticipación (s)
    t: float = 0.0  # violación de ventana horaria (s)
    u: float = 0.0  # pares de categorías sindicales no permitidas

    def is_clean(self, eps: float = 1e-6) -> bool:
        return (self.q + self.r + self.d + self.t + self.u) <= eps

    def __add__(self, other: "Violations") -> "Violations":
        return Violations(
            q=self.q + other.q,
            r=self.r + other.r,
            d=self.d + other.d,
            t=self.t + other.t,
            u=self.u + other.u,
        )

    def to_dict(self) -> dict[str, float]:
        return {"q": self.q, "r": self.r, "d": self.d, "t": self.t, "u": self.u}


# ---------------------------------------------------------------------------
# Adaptive weight tracker
# ---------------------------------------------------------------------------
@dataclass
class WeightTracker:
    """Five Pilati-style penalty weights with multiplicative updates."""

    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0
    epsilon: float = 1.0
    phi: float = 1.0

    delta_lo: float = 1.05
    delta_hi: float = 1.10
    w_min: float = 1e-3
    w_max: float = 1e4
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def _adjust(self, w: float, violated: bool) -> float:
        delta = float(self.rng.uniform(self.delta_lo, self.delta_hi))
        new = w * delta if violated else w / delta
        return float(np.clip(new, self.w_min, self.w_max))

    def update(self, v: Violations) -> None:
        self.alpha = self._adjust(self.alpha, v.q > 1e-6)
        self.beta = self._adjust(self.beta, v.r > 1e-6)
        self.gamma = self._adjust(self.gamma, v.d > 1e-6)
        self.epsilon = self._adjust(self.epsilon, v.t > 1e-6)
        self.phi = self._adjust(self.phi, v.u > 1e-6)


# ---------------------------------------------------------------------------
# Route walker
# ---------------------------------------------------------------------------
def _coord_of_node(instance: "Instance", node: int, n: int) -> tuple[float, float]:
    """Return ``(lat, lon)`` for a node in the MILP indexing convention."""
    if node == 0 or node == 2 * n + 1:
        return (0.0, 0.0)
    if 1 <= node <= n:
        info = instance.pax_dict(node)
        return info["pickup_lat"], info["pickup_lon"]
    info = instance.pax_dict(node - n)
    return info["delivery_lat"], info["delivery_lon"]


@dataclass
class _RouteEval:
    cost: float
    violations: Violations
    start_times: dict[int, float]
    loads: dict[int, int]


def evaluate_route(route: Route, instance: "Instance") -> _RouteEval:
    """Evaluate cost and violations for a single route.

    Uses a two-pass schedule to correct ride-time accounting via Forward Time
    Slack (FTS).  ASAP scheduling counts idle waiting at the delivery location
    as ride-time; FTS quantifies how much we could delay the pickup to eliminate
    that idle, giving a tighter (and fairer) violation estimate.

    Pass 1 — forward ASAP pass: compute scheduled times, loads, and all
    violations except ride-time.  Also track idle time at each delivery.
    Pass 2 — FTS backward pass: for each node compute the minimum downstream
    window slack, then credit that slack against ride-time excess.
    """
    n = instance.n_passengers()
    s_pickup = float(instance.others["pickup_duration"])
    s_delivery = float(instance.others["delivery_duration"])
    cost_per_meter = float(instance.others["cost_per_meter"])

    # Pasajeros de viaje único: cacheados en la instancia para evitar recalcular cada llamada.
    solo_pids: set[int] = instance.solo_passenger_ids

    nodes = list(route.nodes)
    if not nodes:
        return _RouteEval(0.0, Violations(), {}, {})

    cap = float(instance.vehicle_capacity(route.vehicle_type))
    fixed_cost = float(instance.vehicle_fixed_cost(route.vehicle_type))

    cost = fixed_cost
    v = Violations()
    times: dict[int, float] = {}
    loads: dict[int, int] = {}
    l_windows: dict[int, float] = {}   # latest feasible service start (for FTS)

    pickup_times: dict[int, float] = {}
    delivery_times: dict[int, float] = {}  # pid -> delivery service start
    idle_at_delivery: dict[int, float] = {}  # pid -> wait at delivery before window
    pax_M_r: dict[int, float] = {}
    categories_seen: set[int] = set()
    load = 0
    time_now = 0.0
    last_coord: tuple[float, float] | None = None

    # ------------------------------------------------------------------ Pass 1
    for idx, node in enumerate(nodes):
        if node == 0:
            times[node] = 0.0
            loads[node] = 0
            l_windows[node] = float("inf")
            continue
        if node == 2 * n + 1:
            times[node] = time_now
            loads[node] = load
            l_windows[node] = float("inf")
            continue

        is_pickup = 1 <= node <= n
        pid = node if is_pickup else node - n
        coord = _coord_of_node(instance, node, n)
        info = instance.pax_dict(pid)
        priority = info["priority"]
        sigma_i = info["sigma_i"]
        W_r, M_r = instance.union[priority]

        # Primera visita real: el arco desde el depósito es gratuito (depósito virtual).
        if last_coord is None:
            arc_tau = 0.0
            arc_dist = 0.0
        else:
            arc_tau = instance.tau(last_coord, coord)
            arc_dist = instance.distance(last_coord, coord)
        cost += cost_per_meter * arc_dist
        arrival = time_now + arc_tau

        if is_pickup:
            categories_seen.add(priority)
            e_i, l_i = instance.effective_pickup_window(pid)
            start = max(arrival, e_i)
            l_windows[node] = l_i
            if start > l_i:
                v.t += start - l_i
            load += 1
            if load > cap:
                v.q += load - cap
            if pid in solo_pids and load > 1:
                v.q += load - 1
            pickup_times[pid] = start
            pax_M_r[pid] = M_r
            times[node] = start
            loads[node] = load
            time_now = start + s_pickup
        else:  # delivery
            e_d = max(0.0, sigma_i - W_r - s_delivery)
            l_d = sigma_i - s_delivery
            start = max(arrival, e_d)
            l_windows[node] = l_d
            if start > l_d:
                v.t += start - l_d
            advance = sigma_i - (start + s_delivery)
            if advance > W_r:
                v.d += advance - W_r
            # idle = time vehicle waits at delivery before window opens (ASAP artefact)
            idle_at_delivery[pid] = max(0.0, start - arrival)
            delivery_times[pid] = start
            if pid not in pickup_times:
                v.t += sigma_i
            load -= 1
            times[node] = start
            loads[node] = load
            time_now = start + s_delivery
        last_coord = coord

    # ------------------------------------------------------------------ Pass 2: FTS
    # fts[node] = min_{j >= pos(node)} (l_windows[j] - times[j])
    # = maximum delay we can add at `node` without violating any downstream window.
    fts: dict[int, float] = {}
    _running_min: float = float("inf")
    for node in reversed(nodes):
        lw = l_windows.get(node, float("inf"))
        if lw < float("inf"):
            slack = lw - times.get(node, 0.0)
            if slack < _running_min:
                _running_min = slack
        fts[node] = max(0.0, _running_min) if _running_min < float("inf") else 0.0

    # ------------------------------------------------------------------ Ride-time with FTS
    # Corrected: credit available pickup delay (bounded by idle and FTS) against excess.
    # Delaying pickup by Δ ≤ idle reduces ride time by exactly Δ; for Δ > idle
    # ride time collapses to pure travel time (≤ M_r for non-solo passengers).
    # The FTS at the pickup node caps the delay to respect all downstream windows.
    for pid, t_delivery in delivery_times.items():
        if pid in solo_pids or pid not in pickup_times:
            continue
        M_r = pax_M_r.get(pid, 0.0)
        ride = t_delivery - (pickup_times[pid] + s_pickup)
        if ride > M_r:
            idle = idle_at_delivery.get(pid, 0.0)
            # pickup node id == pid (1 ≤ pid ≤ n)
            available = min(idle, fts.get(pid, 0.0))
            v.r += max(0.0, ride - M_r - available)

    # Sindical: cuenta violaciones.
    # Regla: a lo sumo 2 categorías, y deben ser consecutivas (|a-b| <= 1).
    cats = sorted(categories_seen)
    u_count = 0
    if len(cats) > 2:
        u_count += len(cats) - 2
    for a, b in zip(cats, cats[1:], strict=False):
        if abs(a - b) > 1:
            u_count += 1
    v.u += u_count

    return _RouteEval(cost=cost, violations=v, start_times=times, loads=loads)


# ---------------------------------------------------------------------------
# Solution-level evaluator
# ---------------------------------------------------------------------------
def evaluate_solution(sol: Solution, instance: "Instance") -> tuple[float, Violations]:
    """Return ``(cost, violations)`` for a complete solution."""
    cost = 0.0
    v = Violations()
    for route in sol.routes:
        ev = evaluate_route(route, instance)
        cost += ev.cost
        v = v + ev.violations
    return cost, v


def penalised_score(cost: float, v: Violations, w: WeightTracker) -> float:
    """Return ``f(s) = c(s) + α q + β r + γ d + ε t + φ u``."""
    return (
        cost
        + w.alpha * v.q
        + w.beta * v.r
        + w.gamma * v.d
        + w.epsilon * v.t
        + w.phi * v.u
    )


def refresh_solution_metrics(sol: Solution, instance: "Instance") -> None:
    total_cost = 0.0
    total_var = 0.0
    total_fix = 0.0
    feasible = True
    for route in sol.routes:
        ev = evaluate_route(route, instance)
        route.start_times = ev.start_times
        route.loads = ev.loads
        total_cost += ev.cost
        total_fix += float(instance.vehicle_fixed_cost(route.vehicle_type))
        total_var += ev.cost - float(instance.vehicle_fixed_cost(route.vehicle_type))
        if not ev.violations.is_clean():
            feasible = False
    sol.total_cost = total_cost
    sol.fixed_cost = total_fix
    sol.variable_cost = total_var
    sol.is_feasible = feasible
