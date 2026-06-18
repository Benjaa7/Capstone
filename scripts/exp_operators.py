"""Experimento A/B de operadores: corre el ALNS con distintas configuraciones sobre
la MISMA instancia y el MISMO warm-start, reportando las métricas del motor.

Como todas las configs comparten instancia, warm-start y seed, la única diferencia
es la configuración de operadores/LS — una comparación limpia a igual tiempo de pared.

Uso:
    python scripts/exp_operators.py --instance PM --time-limit 150
"""

from __future__ import annotations

import argparse
import copy
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from src.alns.engine import ALNSConfig, run_alns  # noqa: E402
from src.baselines.miope import MiopeSolver  # noqa: E402
from src.data import Instance  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instance", default="PM", choices=["AM", "PM"])
    p.add_argument("--time-limit", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-td", action="store_true")
    args = p.parse_args()

    print(f"Cargando {args.instance}...")
    inst = Instance.from_files(args.instance)
    inst._ensure_avg_lookup()
    for _, row in inst.passengers.iterrows():
        inst.effective_pickup_window(int(row["id"]))
    inst._ensure_vehicle_cache()
    if not args.no_td:
        print("XGBoost batch...")
        inst.use_xgboost_batch(verbose=False)
    _ = inst.solo_passenger_ids

    print("Miope warm-start...")
    miope = MiopeSolver(inst).solve()
    print(f"  Miope: {miope.total_cost:,.0f} CLP, {miope.n_vehicles_used} veh\n")

    common = dict(
        max_iter=10_000_000, t_tot=float(args.time_limit), t_last=500,
        seed=args.seed, verbose=False, log_every=10_000_000, r_tolerance=0.0,
    )
    if args.instance in ("AM", "PM"):
        common.update(k_min=4, k_max=10)

    configs = {
        "baseline": dict(local_search=False),
        "oropt_violated": dict(local_search=True, ls_only_violated=True),
        "oropt_all": dict(local_search=True, ls_only_violated=False),
    }

    print(f"{'config':<16} {'feas':<6} {'costo':>12} {'veh':>5} {'viol_resid':>11} {'iters':>7}")
    print("-" * 64)
    for label, extra in configs.items():
        cfg = ALNSConfig(initial=copy.deepcopy(miope), **common, **extra)
        res = run_alns(inst, cfg)
        feas = bool(res.metadata.get("feasible_found"))
        cost = res.best.total_cost
        veh = res.best.n_vehicles_used
        resid = res.metadata.get("fallback_violation_sum") or 0.0
        print(f"{label:<16} {str(feas):<6} {cost:>12,.0f} {veh:>5} {resid:>11,.1f} {res.iterations:>7}")

    print(f"\n(ref) Miope: {miope.total_cost:,.0f} CLP, {miope.n_vehicles_used} veh")


if __name__ == "__main__":
    main()
