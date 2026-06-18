"""Genera el reporte completo de resultados del TD-HDARP en Markdown y texto plano.

Carga, por instancia (AM y PM): el caso base (heurística miope), el modelo final
(ALNS + TD) y sus metadatos; calcula los KPIs y la evaluación cruzada A/B/C; y escribe
``results/reporte_resultados.md`` y ``results/reporte_resultados.txt``.

Uso:
    python scripts/generate_report.py
    python scripts/generate_report.py --out-md results/reporte.md --out-txt results/reporte.txt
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

from src.reports.cross_eval import evaluate_instance  # noqa: E402
from src.reports.render import build_report  # noqa: E402

INSTANCES = {
    "AM": {
        "label": "AM (620 pax)",
        "base": "results/caso_base_am.json",
        "td": "results/alns_am_td_n620.json",
        "td_meta": "results/alns_am_td_n620.meta.json",
    },
    "PM": {
        "label": "PM (347 pax)",
        "base": "results/caso_base_pm.json",
        "td": "results/alns_pm_td_n347.json",
        "td_meta": "results/alns_pm_td_n347.meta.json",
    },
}


def _load_json(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-md", type=Path, default=Path("results/reporte_resultados.md"))
    p.add_argument("--out-txt", type=Path, default=Path("results/reporte_resultados.txt"))
    p.add_argument("--date", default=None, help="Fecha a estampar en el reporte (por defecto: hoy).")
    args = p.parse_args()

    results = []
    params = {"date": args.date, "strict": True, "r_tolerance": 0.0, "seed": "—", "time_limit": "—"}
    for inst_id, cfg in INSTANCES.items():
        print(f"Evaluando instancia {inst_id}...")
        res = evaluate_instance(inst_id, cfg["base"], cfg["td"])
        res["label"] = cfg["label"]
        meta = _load_json(cfg["td_meta"])
        if meta:
            res["final_meta"] = meta
            # Propaga la configuración del modelo final al encabezado del reporte.
            if meta.get("r_tolerance") is not None:
                params["r_tolerance"] = meta.get("r_tolerance")
                params["strict"] = bool(meta.get("strict_feasible", True))
        results.append(res)

    if args.date is None:
        # Fecha del sistema (los scripts de workflow no pueden usar Date.now, pero esto es Python).
        from datetime import date
        params["date"] = date.today().isoformat()

    md = build_report(results, params, fmt="md")
    txt = build_report(results, params, fmt="txt")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    args.out_txt.write_text(txt, encoding="utf-8")
    print(f"\nReporte guardado en:\n  {args.out_md}\n  {args.out_txt}")


if __name__ == "__main__":
    main()
