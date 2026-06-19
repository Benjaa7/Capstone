"""ALNS main loop.

* Initial solution from :func:`construct_initial_solution`.
* Each iteration: roulette-select (destroy, repair); apply; update weights
  with σ₁, σ₂, σ₃; update penalty weights via ``WeightTracker``; accept the
  candidate if the dynamic-penalty score improves; if no improvement for
  ``t_last`` iterations, force diversification.
* Stop after ``t_tot`` wall-clock seconds or ``max_iter`` iterations.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from src.alns.adaptive import AdaptiveParams, RouletteWheel
from src.alns.construct import FleetPool, construct_initial_solution, construct_regret_k_solution
from src.alns.destroy import DESTROY_OPERATORS, DESTROY_OPERATORS_WITH_DELIVERY_CLUSTER
from src.alns.evaluation import (
    Violations,
    WeightTracker,
    evaluate_solution,
    penalised_score,
    refresh_solution_metrics,
)
from src.alns.localsearch import local_search as ls_local_search
from src.alns.repair import FAST_REPAIR_OPERATORS, REPAIR_OPERATORS
from src.alns.solution import Solution
from src.data.instance import Instance


@dataclass
class ALNSConfig:
    """Hyper-parameters for the ALNS run."""

    max_iter: int = 10_000
    t_tot: float = 30 * 60.0  # wall-clock seconds
    t_last: int = 2_000  # iterations without improvement before diversification
    k_min: int = 2  # minimum requests destroyed per iteration
    k_max: int = 6  # maximum requests destroyed per iteration
    seed: int = 0
    fleet: FleetPool | None = None
    adaptive: AdaptiveParams = field(default_factory=AdaptiveParams)
    log_every: int = 200  # iterations between progress prints
    verbose: bool = True
    initial: Solution | None = None  # use as starting point (e.g., miope)
    r_tolerance: float | None = 0.0  # max ride-time excess (s) admissible for an
    # incumbent. 0.0 (default) => STRICT feasibility; >0 => relaxed (sensitivity);
    # None => legacy behaviour (3600s for TD, 300s for static).
    local_search: bool = False  # apply intra-route Or-opt after each repair
    ls_only_violated: bool = True  # restrict the LS to routes with violations
    # Constructor for the initial solution when config.initial is None.
    # "miope"   → greedy feasible warm-start (default, recommended for AM).
    # "regret2" → regret-2 insertion from empty solution (recommended for PM).
    # "regret3" → regret-3 insertion from empty solution.
    # "pilati"  → Pilati randomized constructor (experimental, often infeasible).
    constructor: str = "miope"
    # Simulated Annealing acceptance for the reference solution.
    # T_start = sa_t_ratio * initial_penalised_score; cools geometrically each iter.
    sa_enabled: bool = True
    sa_t_ratio: float = 0.005   # initial temperature as fraction of starting score
    sa_alpha: float = 0.9997    # geometric cooling factor per iteration
    # Repair operator pool: by default only fast operators (no regret) for n>100.
    # Set True to force regret2/regret3 regardless of instance size — recommended
    # for PM where consolidation quality matters more than iteration throughput.
    use_regret_repair: bool = False
    # Destroy operator pool. False (default) uses the 8-operator pool that
    # reproduces the official results with seed=42. True adds
    # delivery_cluster_removal (9 operators) — changes the random sequence, so
    # it does NOT reproduce the official seed=42 results.
    use_delivery_cluster: bool = False


@dataclass
class ALNSResult:
    """Output of an ALNS run."""

    best: Solution
    best_score: float  # f(s*) = c(s*) when feasible
    cost_history: list[float]
    iterations: int
    runtime_s: float
    metadata: dict[str, object]


def run_alns(instance: Instance, config: ALNSConfig | None = None) -> ALNSResult:
    config = config or ALNSConfig()
    rng = np.random.default_rng(config.seed)

    # Ride-time tolerance for incumbent acceptance.
    #   - 0.0 (default): STRICT feasibility — only fully feasible solutions can
    #     become incumbents (results of the main model never relax constraints).
    #   - >0: relaxed — tolerate up to r_tol seconds of ride-time excess
    #     (reserved for the sensitivity analysis).
    #   - None: legacy behaviour (3600s for TD, 300s for the static case).
    if config.r_tolerance is None:
        r_tol = 3600.0 if getattr(instance, "is_time_dependent", False) else 300.0
    else:
        r_tol = float(config.r_tolerance)

    # 1. Initial solution — choose constructor based on config.constructor.
    if config.initial is not None:
        sol = copy.deepcopy(config.initial)
    elif config.constructor == "regret2":
        sol = construct_regret_k_solution(instance, k_regret=2, fleet=config.fleet, seed=config.seed)
    elif config.constructor == "regret3":
        sol = construct_regret_k_solution(instance, k_regret=3, fleet=config.fleet, seed=config.seed)
    elif config.constructor == "pilati":
        sol = construct_initial_solution(instance, fleet=config.fleet, seed=config.seed)
    else:  # "miope" (default): caller passes initial=miope_sol via config.initial
        # If no initial was provided and constructor=="miope", fall back to Pilati
        # (shouldn't happen in practice — scripts always supply the miope solution).
        sol = construct_initial_solution(instance, fleet=config.fleet, seed=config.seed)
    refresh_solution_metrics(sol, instance)
    cost, viol = evaluate_solution(sol, instance)
    weights = WeightTracker(rng=np.random.default_rng(config.seed + 1))
    score = penalised_score(cost, viol, weights)

    # Accept the initial solution as incumbent only if it is (near-)feasible.
    # With r_tol = 0.0 (default) this reduces to STRICT feasibility. Capacity (q),
    # advance (d), window (t) and union (u) violations are never acceptable
    # regardless of r_tol.
    _near_feasible = viol.is_clean() or (
        viol.q < 1e-6 and viol.r <= r_tol and viol.d < 1e-6
        and viol.t < 1e-6 and viol.u < 1e-6
    )
    best_sol = copy.deepcopy(sol) if _near_feasible else None
    best_score = float("inf") if best_sol is None else cost
    reference_sol = sol
    reference_score = score
    # Raw cost/violations of the current reference. Kept so the reference's
    # penalised score can be RE-EVALUATED under the current (possibly inflated)
    # weights every iteration. Without this the reference stays valued at the
    # weights it was accepted under, while candidates are scored with growing
    # weights — an asymmetry that freezes the search once weights saturate.
    reference_cost = cost
    reference_viol = viol

    # Fallback: la solución de menor violación vista (suma q+r+d+t+u, luego costo).
    # Solo se usa para reportar si NUNCA se encuentra un incumbente estrictamente
    # factible, de modo que la corrida estricta siempre entregue una solución usable.
    def _vsum(v: Violations) -> float:
        return v.q + v.r + v.d + v.t + v.u
    fallback_sol = copy.deepcopy(sol)
    fallback_key = (_vsum(viol), cost)

    # 2. Pre-warm instance caches so first iteration doesn't pay build cost.
    instance._ensure_avg_lookup()
    _ = instance.solo_passenger_ids
    for _, row in instance.passengers.iterrows():
        instance.effective_pickup_window(int(row["id"]))

    # 3. Roulettes — use fast (no regret) operators for large instances unless
    # use_regret_repair is explicitly requested (recommended for PM).
    destroy_pool = (
        DESTROY_OPERATORS_WITH_DELIVERY_CLUSTER
        if config.use_delivery_cluster
        else DESTROY_OPERATORS
    )
    destroy_names = list(destroy_pool.keys())
    _use_full_repair = config.use_regret_repair or instance.n_passengers() <= 100
    _repair_pool = REPAIR_OPERATORS if _use_full_repair else FAST_REPAIR_OPERATORS
    repair_names = list(_repair_pool.keys())
    destroy_rw = RouletteWheel(destroy_names, params=config.adaptive, rng=np.random.default_rng(config.seed + 2))
    repair_rw = RouletteWheel(repair_names, params=config.adaptive, rng=np.random.default_rng(config.seed + 3))

    cost_history: list[float] = [cost]
    iters_since_improve = 0
    started = time.perf_counter()
    iteration = 0

    # SA temperature: start at sa_t_ratio * initial score, cool geometrically.
    _sa_T0 = config.sa_t_ratio * max(abs(score), 1.0) if config.sa_enabled else 0.0

    while iteration < config.max_iter:
        elapsed = time.perf_counter() - started
        if elapsed > config.t_tot:
            break

        d_name = destroy_rw.select()
        r_name = repair_rw.select()
        d_op = destroy_pool[d_name]
        r_op = _repair_pool[r_name]

        # Adaptive k: increase perturbation size when search is stagnating.
        k_base = int(rng.integers(config.k_min, config.k_max + 1))
        if iters_since_improve > config.t_last // 2:
            k = min(k_base * 2, max(config.k_max, 12))
        else:
            k = k_base

        try:
            partial, removed = d_op(reference_sol, k, rng, instance)
            candidate = r_op(partial, removed, rng, instance, weights)
            if config.local_search:
                candidate = ls_local_search(
                    candidate, instance, weights, only_violated=config.ls_only_violated
                )
        except Exception as exc:
            import traceback
            print(f"[iter {iteration}] operator {d_name}/{r_name} EXCEPTION: {exc}", flush=True)
            traceback.print_exc()
            destroy_rw.reward_other(d_name)
            repair_rw.reward_other(r_name)
            iteration += 1
            iters_since_improve += 1
            destroy_rw.end_iteration()
            repair_rw.end_iteration()
            continue

        cand_cost, cand_viol = evaluate_solution(candidate, instance)
        cand_score = penalised_score(cand_cost, cand_viol, weights)

        # Track the least-violating solution as a strict-mode fallback.
        cand_key = (_vsum(cand_viol), cand_cost)
        if cand_key < fallback_key:
            fallback_sol = copy.deepcopy(candidate)
            fallback_key = cand_key

        # Acceptance logic. r_tol = 0.0 (default) => strict feasibility.
        _cand_near_feas = cand_viol.is_clean() or (
            cand_viol.q < 1e-6 and cand_viol.r <= r_tol and cand_viol.d < 1e-6
            and cand_viol.t < 1e-6 and cand_viol.u < 1e-6
        )
        improved_global = _cand_near_feas and cand_cost < best_score - 1e-6
        improved_reference = cand_score < reference_score - 1e-6

        if improved_global:
            best_sol = copy.deepcopy(candidate)
            best_score = cand_cost
            reference_sol = candidate
            reference_score = cand_score
            reference_cost, reference_viol = cand_cost, cand_viol
            destroy_rw.reward_global_best(d_name)
            repair_rw.reward_global_best(r_name)
            iters_since_improve = 0
        elif improved_reference:
            reference_sol = candidate
            reference_score = cand_score
            reference_cost, reference_viol = cand_cost, cand_viol
            destroy_rw.reward_reference(d_name)
            repair_rw.reward_reference(r_name)
            iters_since_improve = 0
        else:
            # Simulated Annealing acceptance: accept worsening reference with
            # probability exp(-Δ/T).  Helps escape local optima, especially
            # when no feasible solution has been found yet (PM scenario).
            _sa_accepted = False
            if config.sa_enabled and _sa_T0 > 0.0:
                _T = _sa_T0 * (config.sa_alpha ** iteration)
                _delta = cand_score - reference_score
                if _delta > 0 and _T > 1e-10:
                    if rng.uniform() < np.exp(-_delta / _T):
                        reference_sol = candidate
                        reference_score = cand_score
                        reference_cost, reference_viol = cand_cost, cand_viol
                        destroy_rw.reward_reference(d_name)
                        repair_rw.reward_reference(r_name)
                        _sa_accepted = True
            if not _sa_accepted:
                destroy_rw.reward_other(d_name)
                repair_rw.reward_other(r_name)
            iters_since_improve += 1

        # Forced diversification: stuck for t_last iterations. If a feasible
        # incumbent exists, snap back to it instead of accepting the current
        # candidate (otherwise infeasible drift persists indefinitely).
        if iters_since_improve >= config.t_last:
            # Reset penalty weights so they don't stay saturated.
            weights.alpha = weights.beta = weights.gamma = weights.epsilon = weights.phi = 1.0
            if best_sol is not None:
                reference_sol = copy.deepcopy(best_sol)
            else:
                # No feasible incumbent yet — restart from the LEAST-VIOLATING
                # solution seen so far (fallback) rather than letting the
                # reference drift. Combined with the weight reset this keeps the
                # search actively driving toward feasibility instead of freezing.
                reference_sol = copy.deepcopy(fallback_sol)
            refresh_solution_metrics(reference_sol, instance)
            reference_cost, reference_viol = evaluate_solution(reference_sol, instance)
            reference_score = penalised_score(reference_cost, reference_viol, weights)
            iters_since_improve = 0

        # Penalty-weight update for next iteration.
        weights.update(cand_viol)
        # Re-base the reference's penalised score under the UPDATED weights so
        # next iteration's comparison is fair (see reference_cost/viol above).
        reference_score = penalised_score(reference_cost, reference_viol, weights)

        cost_history.append(cand_cost if cand_viol.is_clean() else float("nan"))
        destroy_rw.end_iteration()
        repair_rw.end_iteration()
        iteration += 1

        if config.verbose and iteration % config.log_every == 0:
            best_str = f"{best_score:.0f}" if best_score < float("inf") else "—"
            print(
                f"[iter {iteration:5d}] best={best_str:>10s}  "
                f"ref_score={reference_score:.0f}  "
                f"cand_cost={cand_cost:.0f}  feas={cand_viol.is_clean()}  "
                f"d={d_name:>20s}  r={r_name:>10s}",
                flush=True,
            )

    elapsed_total = time.perf_counter() - started

    if best_sol is None:
        # No strictly-feasible incumbent found: report the least-violating solution
        # seen (fallback), con su residuo declarado de forma transparente.
        refresh_solution_metrics(fallback_sol, instance)
        result = ALNSResult(
            best=fallback_sol,
            best_score=float("inf"),
            cost_history=cost_history,
            iterations=iteration,
            runtime_s=elapsed_total,
            metadata={
                "feasible_found": False,
                "r_tolerance": r_tol,
                "strict_feasible": r_tol <= 0.0,
                "fallback_violation_sum": fallback_key[0],
                "fallback_cost": fallback_key[1],
                "destroy_weights": destroy_rw.weights(),
                "repair_weights": repair_rw.weights(),
            },
        )
    else:
        result = ALNSResult(
            best=best_sol,
            best_score=best_score,
            cost_history=cost_history,
            iterations=iteration,
            runtime_s=elapsed_total,
            metadata={
                "feasible_found": True,
                "r_tolerance": r_tol,
                "strict_feasible": r_tol <= 0.0,
                "destroy_weights": destroy_rw.weights(),
                "repair_weights": repair_rw.weights(),
            },
        )
    return result
