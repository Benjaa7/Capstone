"""[OPCIONAL / sensibilidad] ALNS sobre la instancia AM completa con tiempos ESTÁTICOS.

NOTA: este script era el "caso base" anterior. El caso base ahora es la heurística
miope (ver scripts/run_caso_base.py) y el modelo final es ALNS+TD (run_alns_td.py).
Este script se conserva solo como referencia de un ALNS con tiempos estáticos; no
forma parte del pipeline principal (run_all.py).
"""
from src.alns.engine import run_alns, ALNSConfig
from src.data import Instance
from src.baselines.miope import MiopeSolver
import warnings
import json
from pathlib import Path

warnings.filterwarnings("ignore")

inst = Instance.from_files("AM")
print("[OPCIONAL] ALNS estático AM — ya NO es el caso base (ver run_caso_base.py)")
print(f"Instancia AM completa: n={inst.n_passengers()} pasajeros")

# Solución inicial miope
miope = MiopeSolver(inst).solve()
print(f"Miope: {miope.total_cost:.0f} CLP ({miope.n_vehicles_used} vehículos)")

# Ejecutar ALNS (30 minutos)
result = run_alns(inst, ALNSConfig(
    max_iter=100_000,
    t_tot=1800,  # 30 minutos
    t_last=500,
    k_min=4,
    k_max=10,
    seed=42,
    verbose=True,
    log_every=100,
    initial=miope,
))

print(f"ALNS:  {result.best_score:.0f} CLP, iters={result.iterations}, "
      f"tiempo={result.runtime_s:.1f}s, vehículos={result.best.n_vehicles_used}")

if result.best_score < float("inf"):
    pct = (miope.total_cost - result.best_score) / miope.total_cost * 100
    print(f"  Mejora sobre miope: {pct:+.2f}%")
else:
    print("  No se encontró solución factible dentro del límite de tiempo")

print(f"  Pesos destrucción: {result.metadata['destroy_weights']}")
print(f"  Pesos reparación:  {result.metadata['repair_weights']}")

# Guardar resultados
out_dir = Path("results")
out_dir.mkdir(exist_ok=True)
base_name = "alns_am_static_n620"

if result.best is not None:
    result.best.save(out_dir / f"{base_name}.json")

    meta = {
        "instancia": "AM",
        "modo": "Estático (promedio de matrices)",
        "n_pasajeros": len(inst),
        "costo_miope": miope.total_cost,
        "costo_alns": result.best_score,
        "mejora_pct": pct if result.best_score < float("inf") else 0,
        "iteraciones": result.iterations,
        "tiempo_s": result.runtime_s,
        "vehiculos_miope": miope.n_vehicles_used,
        "vehiculos_alns": result.best.n_vehicles_used,
        **result.metadata
    }
    with open(out_dir / f"{base_name}.meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nResultados guardados en {out_dir / base_name}.json")
