"""Ejecuta el ALNS sobre la instancia PM completa — modo estático (Caso Base) y TD (Caso Final).

Uso:
    python scripts/run_full_pm.py                      # estático (por defecto)
    python scripts/run_full_pm.py --td                 # tiempos XGBoost
    python scripts/run_full_pm.py --td --time-limit 3600
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

try:  # consola Windows: evita UnicodeEncodeError con caracteres fuera de cp1252
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from src.alns.engine import ALNSConfig, run_alns
from src.baselines.miope import MiopeSolver
from src.data import Instance


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--td", action="store_true", help="Usar tiempos XGBoost TD (Caso Final)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--time-limit", type=int, default=3600, help="Límite de tiempo en segundos")
    p.add_argument("--r-tolerance", type=float, default=0.0,
                   help="Holgura de ride-time (s) admisible para incumbentes. "
                        "0.0=estricto (modelo principal); >0 para análisis de sensibilidad.")
    p.add_argument("--from-pilati", action="store_true",
                   help="Arrancar el ALNS desde el constructor aleatorizado de Pilati (infactible) en vez del "
                        "warm-start miope. Experimental: bajo factibilidad estricta no converge de forma fiable.")
    p.add_argument("--constructor", default="miope",
                   choices=["miope", "regret2", "regret3", "pilati"],
                   help="Heurística constructiva para la solución inicial del ALNS.")
    p.add_argument("--sa-t-ratio", type=float, default=0.005,
                   help="Temperatura inicial SA como fracción del score inicial. "
                        "Default 0.005 (igual que AM). Aumentar para más exploración.")
    p.add_argument("--sa-alpha", type=float, default=0.9998,
                   help="Factor de enfriamiento geométrico SA por iteración. "
                        "Default 0.9998 (más lento que AM=0.9997) para mantener búsqueda cálida.")
    p.add_argument("--regret-repair", action="store_true",
                   help="Habilitar operadores regret2/regret3 en reparación (más lento, ~2.3s/iter). "
                        "Experimental: en corridas de 1h no mejora PM.")
    p.add_argument("--k-min", type=int, default=4,
                   help="Destrucción mínima de pasajeros por iteración (default: 4).")
    p.add_argument("--k-max", type=int, default=10,
                   help="Destrucción máxima de pasajeros por iteración (default: 10).")
    args = p.parse_args()

    modo = "TD (XGBoost)" if args.td else "Estático (promedio de matrices)"
    print(f"Instancia PM completa — modo: {modo}")
    print("=" * 60)

    inst = Instance.from_files(instance="PM")
    print(f"Pasajeros: {inst.n_passengers()}  Categorías: {inst.category_counts().to_dict()}")

    # Pre-calentar cachés estáticos
    print("Pre-calentando cachés...")
    inst._ensure_avg_lookup()
    for _, row in inst.passengers.iterrows():
        inst.effective_pickup_window(int(row["id"]))
    inst._ensure_vehicle_cache()

    if args.td:
        print("Pre-calculando tablas de tiempos XGBoost (batch)...")
        inst.use_xgboost_batch(verbose=True)

    # Solución miope de referencia (warm-start solo si se pide)
    print("\nCalculando solución miope de referencia...")
    miope_sol = MiopeSolver(inst).solve()
    print(f"  Miope: {miope_sol.total_cost:,.0f} CLP  ({miope_sol.n_vehicles_used} vehículos)")

    constructor = "pilati" if args.from_pilati else args.constructor
    if constructor == "miope":
        initial = miope_sol
    else:
        initial = None
    print(f"  Solución inicial del ALNS: {constructor}")

    use_regret = args.regret_repair
    k_min = args.k_min
    k_max = args.k_max
    print(f"  Regret repair:   {'habilitado (regret2/regret3)' if use_regret else 'deshabilitado (fast only)'}")
    print(f"  k_min/k_max:     {k_min}/{k_max}")
    print(f"  SA t_ratio:      {args.sa_t_ratio}  alpha: {args.sa_alpha}")

    # Ejecutar ALNS
    print("\nEjecutando ALNS...")
    result = run_alns(
        inst,
        ALNSConfig(
            max_iter=100_000,
            t_tot=float(args.time_limit),
            t_last=500,
            k_min=k_min,
            k_max=k_max,
            seed=args.seed,
            verbose=True,
            log_every=100,
            initial=initial,
            constructor=constructor,
            r_tolerance=args.r_tolerance,
            use_regret_repair=use_regret,
            sa_t_ratio=args.sa_t_ratio,
            sa_alpha=args.sa_alpha,
        ),
    )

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
    print(f"  Pesos destrucción: {result.metadata['destroy_weights']}")
    print(f"  Pesos reparación:  {result.metadata['repair_weights']}")

    # Guardar resultados
    tag = "td" if args.td else "static"
    out_path = Path("results") / f"alns_pm_{tag}_n{inst.n_passengers()}.json"
    out_path.parent.mkdir(exist_ok=True)
    result.best.save(out_path)
    meta_path = out_path.with_suffix(".meta.json")
    with meta_path.open("w") as f:
        json.dump({
            "instancia": "PM",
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
            "pesos_destruccion": result.metadata["destroy_weights"],
            "pesos_reparacion": result.metadata["repair_weights"],
        }, f, indent=2)
    print(f"Guardado en: {out_path}")


if __name__ == "__main__":
    main()
