"""Estudio de gap de optimalidad: ALNS vs MILP exacto (Gurobi) sobre instancias reducidas.

Para cada tamaño ``n`` de una escalera:
  1. Reduce la instancia (AM/PM) a ``n`` pasajeros con ``select_case_base``.
  2. Resuelve el subproblema con el ALNS en tiempos ESTÁTICOS (warm-start miope).
     Esta es "nuestra solución" en el subproblema.
  3. Pasa esa solución a Gurobi como warm-start y resuelve el MILP exacto durante un
     presupuesto de tiempo (corto para tamaños chicos; ~20 h para el mayor de la escalera),
     con ``mip_gap=0`` para apretar la cota dual todo lo posible.
  4. Registra costo ALNS, incumbente MILP, cota dual (LB), gap y estado.

Por qué estático↔estático: el MILP solo soporta tiempos estáticos y el objetivo de costo
(fijo + distancia) no depende del tiempo de viaje. Así la comparación es exacta y mide la
calidad de búsqueda del ALNS contra el óptimo del mismo objetivo. (Los KPIs titulares del
modelo final usan XGBoost; este estudio es un comparable de optimalidad, no esos KPIs.)

Salida:
  - results/milp_gap_{am,pm}_n{n}.json  : Solution del MILP por corrida.
  - results/gap_optimalidad_{am,pm}.json: filas (una por tamaño) de la instancia.
  - results/gap_optimalidad.md          : tabla combinada (todas las instancias disponibles).

Uso:
    python scripts/run_milp_gap.py --instance AM --sizes 15,20,25,30,40,50 \
        --time-limit-small 1800 --time-limit-largest 72000 --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

try:  # consola Windows: evita UnicodeEncodeError con caracteres fuera de cp1252
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from src.alns.engine import ALNSConfig, run_alns  # noqa: E402
from src.alns.solution import Solution  # noqa: E402
from src.baselines.miope import MiopeSolver  # noqa: E402
from src.data import Instance  # noqa: E402
from src.data.case_base import select_case_base  # noqa: E402
from src.milp.td_hdarp import FleetSize, MilpConfig, TDHDARPModel  # noqa: E402

RESULTS_DIR = Path("results")

# Códigos de estado de Gurobi (gurobipy.GRB) más comunes; fallback a str(code).
GUROBI_STATUS = {
    1: "LOADED",
    2: "OPTIMAL",
    3: "INFEASIBLE",
    4: "INF_OR_UNBD",
    5: "UNBOUNDED",
    9: "TIME_LIMIT",
    11: "INTERRUPTED",
    13: "SUBOPTIMAL",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Estudio de gap de optimalidad ALNS vs MILP")
    p.add_argument("--instance", default="AM", choices=["AM", "PM"])
    p.add_argument(
        "--sizes",
        default="15,20,25,30,40,50",
        help="Lista de tamaños separados por coma (pasajeros). El mayor recibe --time-limit-largest.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--time-limit-small",
        type=int,
        default=1800,
        help="Límite Gurobi (s) para los tamaños que NO son el mayor de la escalera.",
    )
    p.add_argument(
        "--time-limit-largest",
        type=int,
        default=72_000,
        help="Límite Gurobi (s) para el tamaño mayor de la escalera (~20 h por defecto).",
    )
    p.add_argument("--alns-time", type=int, default=60, help="Tiempo del ALNS por tamaño (s).")
    p.add_argument("--threads", type=int, default=0, help="Hilos de Gurobi (0 = todos).")
    p.add_argument("--fleet-margin", type=int, default=2, help="Vehículos extra sobre los usados por el ALNS.")
    p.add_argument(
        "--node-file-start",
        type=float,
        default=0.5,
        help="GB de RAM del árbol B&B antes de que Gurobi lo vuelque a disco (0 = desactivado).",
    )
    p.add_argument("--quiet", action="store_true", help="Suprimir el log de Gurobi.")
    return p.parse_args()


def _alns_static_solution(cb: Instance, alns_time: int, seed: int) -> tuple[Solution, float, bool]:
    """Corre el ALNS estático sobre la instancia reducida. Devuelve (solución, costo, factible)."""
    miope_sol = MiopeSolver(cb).solve()
    result = run_alns(
        cb,
        ALNSConfig(
            max_iter=100_000,
            t_tot=float(alns_time),
            t_last=500,
            seed=seed,
            verbose=False,
            log_every=1000,
            initial=miope_sol,
            constructor="miope",
            r_tolerance=0.0,
        ),
    )
    feasible = bool(result.metadata.get("feasible_found", result.best_score < float("inf")))
    cost = result.best_score if feasible else result.best.total_cost
    return result.best, float(cost), feasible


def _fleet_from_solution(sol: Solution, inst: Instance, margin: int) -> FleetSize:
    """Dimensiona el pool del MILP a partir de las rutas de la solución ALNS."""
    n_common = sum(1 for r in sol.routes if r.vehicle_type == "Common")
    n_large = sum(1 for r in sol.routes if r.vehicle_type == "Large")
    common = min(inst.vehicle_stock("Common"), n_common + margin)
    large = min(inst.vehicle_stock("Large"), n_large + margin)
    # Garantiza al menos un vehículo de cada tipo disponible si hay stock.
    common = max(common, min(1, inst.vehicle_stock("Common")))
    large = max(large, min(0, inst.vehicle_stock("Large")))
    return FleetSize(common=common, large=large)


def _safe_obj_bound(model: TDHDARPModel) -> float:
    try:
        return float(model.model.ObjBound)  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        return float("nan")


def _gap_pct(alns_cost: float, bound: float) -> float:
    if not math.isfinite(alns_cost) or not math.isfinite(bound) or bound <= 0:
        return float("nan")
    return (alns_cost - bound) / bound * 100.0


def run_one(args: argparse.Namespace, n: int, time_limit: int) -> dict:
    print("\n" + "=" * 70)
    print(f"[{args.instance}] n={n}  |  ALNS {args.alns_time}s  |  Gurobi {time_limit}s")
    print("=" * 70)

    full = Instance.from_files(instance=args.instance)
    cb = select_case_base(full, n=n, seed=args.seed)

    print("Resolviendo subproblema con ALNS (estático)...")
    alns_sol, alns_cost, alns_feasible = _alns_static_solution(cb, args.alns_time, args.seed)
    print(
        f"  ALNS: {alns_cost:,.0f} CLP  ({alns_sol.n_vehicles_used} veh)  "
        f"factible={alns_feasible}"
    )

    fleet = _fleet_from_solution(alns_sol, cb, args.fleet_margin)
    print(f"  Pool MILP: Common={fleet.common}, Large={fleet.large}")

    print("Construyendo y resolviendo MILP (Gurobi)...")
    model = TDHDARPModel(
        cb,
        fleet_size=fleet,
        config=MilpConfig(
            time_dependent=False,
            time_limit_s=time_limit,
            mip_gap=0.0,
            threads=args.threads,
            verbose=not args.quiet,
        ),
        warm_start=alns_sol,
    )
    # Construir explícitamente para poder configurar NodefileStart antes de resolver.
    model.build()
    if args.node_file_start > 0 and model.model is not None:
        model.model.Params.NodefileStart = args.node_file_start
        model.model.Params.NodefileDir = str(RESULTS_DIR)

    try:
        milp_sol = model.solve()
        status_code = int(milp_sol.metadata.get("status", -1))
        status = GUROBI_STATUS.get(status_code, str(status_code))
        bound = _safe_obj_bound(model)
        milp_cost = milp_sol.total_cost if milp_sol.is_feasible and milp_sol.routes else float("nan")
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERROR] Gurobi falló: {exc}")
        # Intentar recuperar lo que Gurobi tenga antes del crash.
        try:
            bound = _safe_obj_bound(model)
        except Exception:  # noqa: BLE001
            bound = float("nan")
        status = "ERROR"
        milp_cost = float("nan")
        milp_sol = None

    milp_vehicles = milp_sol.n_vehicles_used if milp_sol is not None else 0
    milp_gap_reported = float(milp_sol.metadata.get("mip_gap", float("nan"))) if milp_sol is not None else float("nan")
    runtime_s = float(milp_sol.metadata.get("runtime_s", float("nan"))) if milp_sol is not None else float("nan")

    row = {
        "instance": args.instance,
        "n": n,
        "alns_cost": alns_cost,
        "alns_vehicles": alns_sol.n_vehicles_used,
        "alns_feasible": alns_feasible,
        "milp_incumbent": milp_cost,
        "milp_vehicles": milp_vehicles,
        "milp_bound": bound,
        "milp_gap_reported": milp_gap_reported,
        "gap_alns_vs_bound_pct": _gap_pct(alns_cost, bound),
        "status": status,
        "runtime_s": runtime_s,
        "fleet": {"common": fleet.common, "large": fleet.large},
    }

    out_sol = RESULTS_DIR / f"milp_gap_{args.instance.lower()}_n{n}.json"
    if milp_sol is not None:
        milp_sol.save(out_sol)

    print("-" * 70)
    def _fmt(v: float) -> str:
        return f"{v:,.0f}" if math.isfinite(v) else "—"
    print(
        f"  MILP incumbente: {_fmt(milp_cost)} CLP  |  cota dual (LB): {_fmt(bound)} CLP  "
        f"|  estado: {status}"
    )
    gap_v = row["gap_alns_vs_bound_pct"]
    gap_s = f"{gap_v:.2f}%" if math.isfinite(gap_v) else "—"
    print(f"  Gap ALNS vs LB:  {gap_s}  |  runtime: {_fmt(runtime_s)}s")
    print(f"  Guardado: {out_sol}")
    return row


def write_markdown() -> None:
    """Genera la tabla combinada a partir de los JSON por instancia disponibles."""
    rows: list[dict] = []
    for inst in ("AM", "PM"):
        f = RESULTS_DIR / f"gap_optimalidad_{inst.lower()}.json"
        if f.exists():
            rows.extend(json.loads(f.read_text(encoding="utf-8")))
    if not rows:
        return

    lines = [
        "# Gap de optimalidad — ALNS vs MILP exacto (Gurobi)",
        "",
        "Comparación estático↔estático sobre instancias reducidas. La cota dual (LB) es el",
        "límite inferior de Gurobi; `Gap ALNS vs LB` = (costo ALNS − LB) / LB. Estado OPTIMAL",
        "significa que el incumbente MILP es el óptimo probado.",
        "",
        "| Instancia | n | ALNS (CLP) | MILP incumbente (CLP) | Cota dual LB (CLP) | Gap ALNS vs LB | Estado | Tiempo (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        def fmt(v: float) -> str:
            return f"{v:,.0f}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"

        gap = r.get("gap_alns_vs_bound_pct", float("nan"))
        gap_s = f"{gap:.2f}%" if math.isfinite(gap) else "—"
        lines.append(
            f"| {r['instance']} | {r['n']} | {fmt(r['alns_cost'])} | {fmt(r['milp_incumbent'])} "
            f"| {fmt(r['milp_bound'])} | {gap_s} | {r['status']} | {fmt(r['runtime_s'])} |"
        )
    (RESULTS_DIR / "gap_optimalidad.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nTabla combinada: {RESULTS_DIR / 'gap_optimalidad.md'}")


def main() -> None:
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    sizes = sorted({int(s) for s in args.sizes.split(",") if s.strip()})
    if not sizes:
        raise SystemExit("Sin tamaños válidos en --sizes")
    largest = max(sizes)

    rows: list[dict] = []
    for n in sizes:
        time_limit = args.time_limit_largest if n == largest else args.time_limit_small
        rows.append(run_one(args, n, time_limit))

    out_rows = RESULTS_DIR / f"gap_optimalidad_{args.instance.lower()}.json"
    out_rows.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFilas de {args.instance} guardadas en: {out_rows}")

    write_markdown()


if __name__ == "__main__":
    main()
