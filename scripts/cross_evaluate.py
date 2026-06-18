"""Evaluación cruzada: robustez del plan base (miope) vs el plan final (ALNS+TD).

Responde la pregunta metodológica central:

  (A) Plan base (miope)    / tiempos estáticos  → como lo ve un planificador sin TD (factible)
  (B) Plan base (miope)    / tiempos XGBoost    → el plan base en condiciones reales
  (C) Plan final (ALNS+TD) / tiempos XGBoost    → nuestro modelo en condiciones reales

B−A muestra cuán frágil es el plan base; B−C muestra el valor de robustez del modelo TD.

Es un envoltorio delgado sobre :func:`src.reports.cross_eval.evaluate_instance` (la misma
lógica que alimenta el reporte completo, evitando duplicación).

Uso:
    python scripts/cross_evaluate.py
"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

try:  # consola Windows: evita UnicodeEncodeError con caracteres fuera de cp1252
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

from src.reports.cross_eval import evaluate_instance  # noqa: E402

INSTANCES = {
    "AM": {"label": "AM (620 pax)", "base": "results/caso_base_am.json", "td": "results/alns_am_td_n620.json"},
    "PM": {"label": "PM (347 pax)", "base": "results/caso_base_pm.json", "td": "results/alns_pm_td_n347.json"},
}


def _pct(n: int, total: int) -> str:
    return f"{n:>3} / {total:<3} ({100.0 * n / total if total else 0.0:5.1f}%)"


def _print_instance(res: dict) -> None:
    label = res.get("label", res["instance"])
    print()
    print("=" * 72)
    print(f"  ANÁLISIS CRUZADO — {label}")
    print("=" * 72)
    if not res.get("has_base") and not res.get("has_td"):
        print("  Sin archivos de solución — se omite.")
        return
    if res.get("xgb_ok") is False:
        print(f"  [!] XGBoost no disponible: {res.get('xgb_error')}")

    print()
    print(f"  {'Escenario':<38}  {'Costo (CLP)':>14}  {'Rutas c/ violación'}")
    print(f"  {'-' * 38}  {'-' * 14}  {'-' * 20}")
    labels = {
        "A": "(A) Base (miope) / tiempos estáticos",
        "B": "(B) Base (miope) / tiempos XGBoost",
        "C": "(C) Final (ALNS+TD) / tiempos XGBoost",
    }
    for key in ("A", "B", "C"):
        comp = res.get(key)
        if comp is None:
            continue
        print(f"  {labels[key]:<38}  {comp['eval_cost']:>14,.0f}  "
              f"{_pct(comp['routes_any_violation'], comp['total_routes'])}")

    if "degradation" in res:
        print()
        print(f"  Rutas del plan base que se vuelven infactibles bajo tiempos reales: +{res['degradation']}")
    if "saving" in res:
        print(f"  Robustez del modelo TD (B-C): -{res['saving']} rutas infactibles "
              f"({res.get('saving_pct', 0.0):.1f}% de reduccion)")


def main() -> None:
    print("=" * 72)
    print("  EVALUACIÓN CRUZADA: ROBUSTEZ DE PLANES BAJO TIEMPOS REALES")
    print("=" * 72)
    print("  ¿Las rutas planificadas con tiempos estáticos siguen siendo factibles")
    print("  al ejecutarse con tiempos reales (XGBoost)?")
    for name, cfg in INSTANCES.items():
        res = evaluate_instance(name, cfg["base"], cfg["td"])
        res["label"] = cfg["label"]
        _print_instance(res)
    print()


if __name__ == "__main__":
    main()
