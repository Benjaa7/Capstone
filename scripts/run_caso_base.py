"""CASO BASE del TD-HDARP: solución de la heurística constructiva miope.

El caso base es deliberadamente simple — una asignación greedy factible que la
contraparte podría implementar sin un experto en optimización — y sirve como punto
de comparación directo para el modelo final (ALNS + TD), que itera a partir de una
solución inicial mediante destroy/repair.

Corre `MiopeSolver` sobre las instancias COMPLETAS (AM=620, PM=347) con tiempos
estáticos (promedio de las matrices del proveedor; sin XGBoost) y guarda la solución
y sus KPIs.

Uso:
    python scripts/run_caso_base.py --instance both
    python scripts/run_caso_base.py --instance AM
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

from src.baselines.miope import MiopeSolver  # noqa: E402
from src.data import Instance  # noqa: E402
from src.reports.kpis import solution_kpis  # noqa: E402


def _warm(inst: Instance) -> None:
    """Pre-calienta los cachés estáticos de la instancia (mismo patrón que run_alns_td.py)."""
    inst._ensure_avg_lookup()
    for _, row in inst.passengers.iterrows():
        inst.effective_pickup_window(int(row["id"]))
    inst._ensure_vehicle_cache()


def run_one(instance_id: str, out_dir: Path) -> dict:
    print("=" * 64)
    print(f"  CASO BASE (heurística miope) — instancia {instance_id}")
    print("=" * 64)
    inst = Instance.from_files(instance=instance_id)
    print(f"Pasajeros: {inst.n_passengers()}  Categorías: {inst.category_counts().to_dict()}")
    _warm(inst)

    sol = MiopeSolver(inst).solve()
    kpis = solution_kpis(sol, inst)
    comp = kpis["compliance"]

    print(f"Costo total:    {kpis['total_cost']:>14,.0f} CLP")
    print(f"  Fijo:         {kpis['fixed_cost']:>14,.0f} CLP")
    print(f"  Variable:     {kpis['variable_cost']:>14,.0f} CLP")
    print(f"Vehículos:      {kpis['n_vehicles']}  por tipo: {kpis['vehicles_by_type']}")
    print(f"Cumplimiento (rutas):     {comp['route_compliance_rate'] * 100:6.2f}%  "
          f"({comp['routes_clean']}/{comp['total_routes']})")
    print(f"Cumplimiento (pasajeros): {comp['passenger_compliance_rate'] * 100:6.2f}%")
    print("=" * 64)

    tag = instance_id.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    sol.save(out_dir / f"caso_base_{tag}.json")
    meta = {
        "instancia": instance_id,
        "solver": "miope (caso base)",
        "modo": "Estático (promedio de matrices del proveedor)",
        "n_pasajeros": kpis["n_passengers"],
        "costo_total": kpis["total_cost"],
        "costo_fijo": kpis["fixed_cost"],
        "costo_variable": kpis["variable_cost"],
        "vehiculos": kpis["n_vehicles"],
        "vehiculos_por_tipo": kpis["vehicles_by_type"],
        "cumplimiento_rutas": comp["route_compliance_rate"],
        "cumplimiento_pasajeros": comp["passenger_compliance_rate"],
        "rutas_limpias": comp["routes_clean"],
        "rutas_totales": comp["total_routes"],
    }
    with (out_dir / f"caso_base_{tag}.meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Guardado en {out_dir / f'caso_base_{tag}.json'}\n")
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--instance", default="both", choices=["AM", "PM", "both"])
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    args = p.parse_args()
    targets = ["AM", "PM"] if args.instance == "both" else [args.instance]
    for inst_id in targets:
        run_one(inst_id, args.out_dir)


if __name__ == "__main__":
    main()
