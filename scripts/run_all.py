"""Orquestador del pipeline completo del TD-HDARP.

Ejecuta, en orden, cada paso como un subproceso independiente (aísla la memoria de
XGBoost entre instancias y es más robusto que compartir un único proceso):

  (a) Caso base miope AM + PM        -> results/caso_base_{am,pm}.json
  (b) Modelo final ALNS+TD AM        -> results/alns_am_td_n620.json   (factibilidad estricta)
  (c) Modelo final ALNS+TD PM        -> results/alns_pm_td_n347.json   (factibilidad estricta)
  (d) Evaluación cruzada (consola)
  (e) Reporte completo (.md/.txt)    -> results/reporte_resultados.{md,txt}

Uso:
    python scripts/run_all.py --time-limit 3600
    python scripts/run_all.py --time-limit 3600 --skip-base       # reusa el caso base ya guardado
    python scripts/run_all.py --skip-td --skip-base               # solo regenera el reporte
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

try:  # consola Windows: evita UnicodeEncodeError con caracteres fuera de cp1252
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass


def run_step(name: str, cmd: list[str], keep_going: bool) -> bool:
    print("\n" + "#" * 72)
    print(f"#  PASO: {name}")
    print(f"#  cmd: {' '.join(cmd)}")
    print("#" * 72, flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT))
    ok = proc.returncode == 0
    if not ok:
        print(f"[!] El paso '{name}' terminó con código {proc.returncode}.")
        if not keep_going:
            print("    Abortando (usa --keep-going para continuar pese a errores).")
    return ok


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--time-limit", type=int, default=3600, help="Límite de tiempo (s) por corrida ALNS.")
    p.add_argument("--r-tolerance", type=float, default=0.0,
                   help="Holgura de ride-time (s). 0.0=estricto (modelo principal).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-base", action="store_true", help="No recalcular el caso base miope.")
    p.add_argument("--skip-td", action="store_true", help="No recalcular el modelo final ALNS+TD.")
    p.add_argument("--skip-cross", action="store_true", help="No imprimir la evaluación cruzada.")
    p.add_argument("--skip-report", action="store_true", help="No regenerar el reporte .md/.txt.")
    p.add_argument("--from-pilati", action="store_true",
                   help="Arrancar el ALNS final desde Pilati (experimental; por defecto warm-start miope).")
    p.add_argument("--keep-going", action="store_true", help="Continuar aunque un paso falle.")
    args = p.parse_args()

    tl = str(args.time_limit)
    rt = str(args.r_tolerance)
    seed = str(args.seed)
    pilati_flag = ["--from-pilati"] if args.from_pilati else []
    steps: list[tuple[str, list[str]]] = []

    if not args.skip_base:
        steps.append(("Caso base miope (AM + PM)",
                      [PY, "scripts/run_caso_base.py", "--instance", "both"]))
    if not args.skip_td:
        steps.append(("Modelo final ALNS+TD — AM",
                      [PY, "scripts/run_alns_td.py", "--instance", "AM",
                       "--time-limit", tl, "--r-tolerance", rt, "--seed", seed] + pilati_flag))
        steps.append(("Modelo final ALNS+TD — PM",
                      [PY, "scripts/run_full_pm.py", "--td",
                       "--time-limit", tl, "--r-tolerance", rt, "--seed", seed] + pilati_flag))
    if not args.skip_cross:
        steps.append(("Evaluación cruzada (consola)", [PY, "scripts/cross_evaluate.py"]))
    if not args.skip_report:
        steps.append(("Reporte de resultados (.md/.txt)", [PY, "scripts/generate_report.py"]))

    print(f"Pipeline TD-HDARP — {len(steps)} pasos "
          f"(time-limit={tl}s, r_tolerance={rt}, seed={seed}).")
    failures = []
    for name, cmd in steps:
        ok = run_step(name, cmd, args.keep_going)
        if not ok:
            failures.append(name)
            if not args.keep_going:
                break

    print("\n" + "=" * 72)
    if failures:
        print(f"Pipeline finalizado con {len(failures)} paso(s) con error: {failures}")
        sys.exit(1)
    print("Pipeline finalizado correctamente.")
    print("Revisa results/reporte_resultados.md y results/reporte_resultados.txt")


if __name__ == "__main__":
    main()
