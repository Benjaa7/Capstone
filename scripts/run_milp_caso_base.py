"""Ejecuta el solver MILP sobre el Caso Base de 30 pasajeros.

Persiste el resultado en ``results/milp_caso_base.json``.

Uso:
    python scripts/run_milp_caso_base.py [--n 30] [--seed 42] [--time-limit 600]
        [--mip-gap 0.01] [--common 18] [--large 6] [--time-dependent]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

# Permite importar ``src/`` al ejecutar directamente desde la raíz del proyecto
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines.miope import MiopeSolver  # noqa: E402
from src.data import Instance  # noqa: E402
from src.data.case_base import select_case_base  # noqa: E402
from src.milp.td_hdarp import FleetSize, MilpConfig, TDHDARPModel  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ejecuta el MILP sobre el Caso Base reducido")
    p.add_argument("--instance", default="AM", choices=["AM", "PM"])
    p.add_argument("--n", type=int, default=30, help="Tamaño del Caso Base (pasajeros)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--time-limit", type=int, default=600, help="Límite de tiempo del solver (s)")
    p.add_argument("--mip-gap", type=float, default=0.01)
    p.add_argument("--threads", type=int, default=0, help="0 = usar todos los núcleos")
    p.add_argument("--common", type=int, default=18, help="Vehículos Common disponibles")
    p.add_argument("--large", type=int, default=6, help="Vehículos Large disponibles")
    p.add_argument("--time-dependent", action="store_true", help="Usar tiempos TD en el MILP")
    p.add_argument("--no-warm-start", action="store_true", help="Omitir warm-start con miope")
    p.add_argument("--quiet", action="store_true", help="Suprimir log de Gurobi")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("results/milp_caso_base.json"),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    warnings.filterwarnings("default")  # mostrar advertencias de usuario (ej. e_i relajado)

    print(f"Cargando instancia {args.instance}...")
    full = Instance.from_files(instance=args.instance)
    print(f"  Instancia completa: {full.n_passengers()} pasajeros")

    print(f"Seleccionando Caso Base (n={args.n}, seed={args.seed})...")
    cb = select_case_base(full, n=args.n, seed=args.seed)
    counts = cb.category_counts()
    print(f"  Distribución por categoría: {counts.to_dict()}")

    warm_sol = None
    if not args.no_warm_start:
        print("Calculando warm-start miope...")
        warm_sol = MiopeSolver(cb).solve()
        print(
            f"  Costo miope: {warm_sol.total_cost:.0f} CLP, "
            f"vehículos usados: {warm_sol.n_vehicles_used}"
        )

    print("Construyendo modelo MILP...")
    model = TDHDARPModel(
        cb,
        fleet_size=FleetSize(common=args.common, large=args.large),
        config=MilpConfig(
            time_dependent=args.time_dependent,
            time_limit_s=args.time_limit,
            mip_gap=args.mip_gap,
            threads=args.threads,
            verbose=not args.quiet,
        ),
        warm_start=warm_sol,
    )
    if model.relaxed_pickup_passengers:
        print(
            f"  AVISO: se relajó pickup_from para {len(model.relaxed_pickup_passengers)} "
            f"pasajeros: {model.relaxed_pickup_passengers}"
        )
    if model.alone_passengers:
        print(f"  Pasajeros que deben viajar solos: {model.alone_passengers}")

    print("Resolviendo con Gurobi...")
    sol = model.solve()

    print("=" * 60)
    print(
        f"Estado: {sol.metadata['status']}  Costo: {sol.total_cost:.0f} CLP  "
        f"Vehículos: {sol.n_vehicles_used}/{len(model.K)}"
    )
    print(f"  Costo fijo:     {sol.fixed_cost:>12.0f} CLP")
    print(f"  Costo variable: {sol.variable_cost:>12.0f} CLP")
    print(f"  MIP gap:        {sol.metadata.get('mip_gap', float('nan')):>12.4f}")
    print(f"  Tiempo:         {sol.metadata['runtime_s']:>12.1f} s")
    print(f"  Factible:       {sol.is_feasible}")
    print("=" * 60)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sol.save(args.out)
    print(f"Guardado en {args.out}")


if __name__ == "__main__":
    main()
