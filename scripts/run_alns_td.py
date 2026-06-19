"""Ejecuta el ALNS sobre la instancia AM completa con tiempos Time-Dependent (XGBoost).

Compara el costo contra la corrida estática almacenada en results/alns_am_static_n620.json.
Uso:
    python scripts/run_alns_td.py [--n N] [--seed S] [--time-limit T]
"""

from __future__ import annotations

import argparse
import json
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
from src.baselines.miope import MiopeSolver  # noqa: E402
from src.data import Instance  # noqa: E402
from src.data.case_base import select_case_base  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=620, help="Número de pasajeros (0=instancia completa)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--time-limit", type=int, default=3600, help="Límite de tiempo en segundos")
    p.add_argument("--no-td", action="store_true", help="Omitir XGBoost (tiempos estáticos)")
    p.add_argument("--instance", default="AM", choices=["AM", "PM"], help="Instancia a resolver")
    p.add_argument("--r-tolerance", type=float, default=0.0,
                   help="Holgura de ride-time (s) admisible para incumbentes. "
                        "0.0=estricto (modelo principal); >0 para análisis de sensibilidad.")
    p.add_argument("--from-pilati", action="store_true",
                   help="Arrancar el ALNS desde el constructor aleatorizado de Pilati (infactible) en vez del "
                        "warm-start miope. Experimental: bajo factibilidad estricta no converge de forma fiable.")
    p.add_argument("--warm-start", default=None,
                   help="Ruta a un JSON de solución (p.ej. results/caso_base_am.json) para usar como "
                        "warm-start del ALNS en lugar de recalcular el miope. Mantiene estable el baseline "
                        "documentado entre corridas.")
    p.add_argument("--constructor", default="miope",
                   choices=["miope", "regret2", "regret3", "pilati"],
                   help="Heurística constructiva para la solución inicial del ALNS. "
                        "'miope' (default): greedy factible. "
                        "'regret2'/'regret3': inserción con arrepentimiento desde solución vacía. "
                        "'pilati': constructor aleatorizado de Pilati (experimental).")
    args = p.parse_args()

    print(f"Cargando instancia {args.instance}...")
    full = Instance.from_files(instance=args.instance)
    if args.n < len(full.passengers):
        inst = select_case_base(full, n=args.n, seed=args.seed)
    else:
        inst = full
    print(f"  Pasajeros: {inst.n_passengers()}  Categorías: {inst.category_counts().to_dict()}")

    # 1. Pre-calentar cachés
    print("Pre-calentando cachés...")
    inst._ensure_avg_lookup()
    for _, row in inst.passengers.iterrows():
        inst.effective_pickup_window(int(row["id"]))
    inst._ensure_vehicle_cache()

    # 2. Miope con tiempos ESTÁTICOS — warm-start garantizado factible.
    # Debe calcularse ANTES de cargar XGBoost: con tiempos reales el miope
    # puede acumular pequeñas violaciones de ride-time (r≈180s en AM) que
    # hacen que el engine no lo acepte como incumbente inicial.
    print("Calculando solución miope de referencia (tiempos estáticos)...")
    miope_sol = MiopeSolver(inst).solve()
    print(f"  Miope (estático): {miope_sol.total_cost:,.0f} CLP  ({miope_sol.n_vehicles_used} vehículos)")

    # 3. Cargar tablas TD con XGBoost (para evaluación dentro del ALNS)
    if not args.no_td:
        print("Pre-calculando tablas de tiempos XGBoost (batch)...")
        inst.use_xgboost_batch(verbose=True)
        modo = "TD (XGBoost)"
    else:
        modo = "Estático (promedio de matrices)"

    print(f"\nModo: {modo}")
    print("=" * 60)

    # Selección de constructor / warm-start.
    # --from-pilati es alias legacy de --constructor pilati.
    constructor = "pilati" if args.from_pilati else args.constructor
    if args.warm_start:
        # Warm-start explícito desde JSON (p.ej. el caso base oficial). Se usa
        # tanto como solución inicial del ALNS como baseline para medir la mejora,
        # de modo que las corridas sean reproducibles contra un baseline estable.
        from src.alns.solution import Solution  # noqa: E402
        initial = Solution.load(args.warm_start)
        miope_sol = initial  # baseline = warm-start cargado
        constructor = "miope"
        print(f"  Warm-start cargado de: {args.warm_start}")
        print(f"  Baseline: {initial.total_cost:,.0f} CLP  ({initial.n_vehicles_used} vehículos)")
    elif constructor == "miope":
        initial = miope_sol
    else:
        initial = None  # el engine construye desde cero con el constructor elegido
    print(f"  Solución inicial del ALNS: {constructor}")

    # 4. Ejecutar ALNS
    print("Ejecutando ALNS...")
    result = run_alns(
        inst,
        ALNSConfig(
            max_iter=100_000,
            t_tot=float(args.time_limit),
            t_last=500,
            seed=args.seed,
            verbose=True,
            log_every=100,
            initial=initial,
            constructor=constructor,
            r_tolerance=args.r_tolerance,
        ),
    )

    # 5. Resultados
    feasible = bool(result.metadata.get("feasible_found", result.best_score < float("inf")))
    final_cost = result.best_score if feasible else result.best.total_cost
    mejora = (miope_sol.total_cost - final_cost) / miope_sol.total_cost * 100
    print()
    print("=" * 60)
    print(f"Modo:         {modo}")
    print(f"Factibilidad: {'ESTRICTA' if result.metadata.get('strict_feasible') else 'relajada'} "
          f"(r_tol={result.metadata.get('r_tolerance')}s)")
    print(f"Miope:        {miope_sol.total_cost:>12,.0f} CLP  ({miope_sol.n_vehicles_used} vehículos)")
    print(f"ALNS mejor:   {final_cost:>12,.0f} CLP  ({result.best.n_vehicles_used} vehículos)")
    print(f"Mejora:       {mejora:+.2f}%")
    if not feasible:
        print(f"[!] Sin factibilidad estricta; se reporta la solucion de menor violacion "
              f"(residuo aprox {result.metadata.get('fallback_violation_sum', 0):.0f}).")
    print(f"Iteraciones:  {result.iterations}")
    print(f"Tiempo:       {result.runtime_s:.1f}s")
    print("=" * 60)

    # 6. Guardar resultados
    tag = "td" if not args.no_td else "static"
    out_path = Path("results") / f"alns_{args.instance.lower()}_{tag}_n{inst.n_passengers()}.json"
    out_path.parent.mkdir(exist_ok=True)
    result.best.save(out_path)
    meta_path = out_path.with_suffix(".meta.json")
    with meta_path.open("w") as f:
        json.dump({
            "instancia": args.instance,
            "modo": modo,
            "solucion_inicial": "pilati" if args.from_pilati else "miope",
            "r_tolerance": result.metadata.get("r_tolerance"),
            "strict_feasible": result.metadata.get("strict_feasible"),
            "feasible_found": feasible,
            "fallback_violation_sum": result.metadata.get("fallback_violation_sum"),
            "n_pasajeros": inst.n_passengers(),
            "costo_miope": miope_sol.total_cost,
            "costo_alns": final_cost,
            "mejora_pct": mejora,
            "iteraciones": result.iterations,
            "tiempo_s": result.runtime_s,
            "vehiculos_miope": miope_sol.n_vehicles_used,
            "vehiculos_alns": result.best.n_vehicles_used,
        }, f, indent=2)
    print(f"Guardado en: {out_path}")


if __name__ == "__main__":
    main()
