"""Renderizado del reporte de resultados del TD-HDARP en Markdown y texto plano.

Recibe la lista de resultados de :func:`src.reports.cross_eval.evaluate_instance`
(enriquecidos con la metadata del modelo final) y produce el reporte completo.
``build_report(..., fmt="md")`` produce Markdown; ``fmt="txt"`` produce texto plano
con tablas de ancho fijo. Toda la lógica de armado de filas se comparte; solo cambia
el renderizado de tablas y encabezados.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Formato de valores
# ---------------------------------------------------------------------------
def _clp(v) -> str:
    return f"{v:,.0f}" if v is not None else "—"


def _pct(x, dec: int = 1) -> str:
    return f"{x:.{dec}f}%" if x is not None else "—"


def _int(v) -> str:
    return f"{v}" if v is not None else "—"


def _sec(v) -> str:
    return f"{v:,.0f}" if (v is not None and v > 1e-6) else "0"


# ---------------------------------------------------------------------------
# Tablas y encabezados (md / txt)
# ---------------------------------------------------------------------------
def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def _txt_table(headers: list[str], rows: list[list[str]]) -> str:
    cols = len(headers)
    widths = [len(h) for h in headers]
    for r in rows:
        for i in range(cols):
            widths[i] = max(widths[i], len(r[i]))
    def fmt_row(cells):
        return "  ".join(c.ljust(widths[i]) for i, c in enumerate(cells))
    out = [fmt_row(headers), "  ".join("-" * widths[i] for i in range(cols))]
    for r in rows:
        out.append(fmt_row(r))
    return "\n".join(out)


def _table(headers, rows, fmt) -> str:
    return _md_table(headers, rows) if fmt == "md" else _txt_table(headers, rows)


def _h(text: str, level: int, fmt: str) -> str:
    if fmt == "md":
        return "#" * level + " " + text
    underline = {1: "=", 2: "=", 3: "-"}.get(level, "-")
    return text + "\n" + underline * len(text)


def _b(text: str, fmt: str) -> str:
    return f"**{text}**" if fmt == "md" else text


# ---------------------------------------------------------------------------
# Secciones
# ---------------------------------------------------------------------------
def _vehicles_str(kpis: dict) -> str:
    by_type = kpis.get("vehicles_by_type", {})
    detail = ", ".join(f"{k}: {v}" for k, v in by_type.items())
    return f"{kpis['n_vehicles']} ({detail})" if detail else f"{kpis['n_vehicles']}"


def _solution_table(kpis: dict, fmt: str, extra: list[list[str]] | None = None) -> str:
    comp = kpis["compliance"]
    rows = [
        ["Costo total (CLP)", _clp(kpis["total_cost"])],
        ["  Costo fijo (flota)", _clp(kpis["fixed_cost"])],
        ["  Costo variable (distancia)", _clp(kpis["variable_cost"])],
        ["Vehículos utilizados", _vehicles_str(kpis)],
        ["Cumplimiento de restricciones (rutas)",
         f"{_pct(comp['route_compliance_rate'] * 100)} ({comp['routes_clean']}/{comp['total_routes']})"],
        ["Cumplimiento de restricciones (pasajeros)", _pct(comp["passenger_compliance_rate"] * 100)],
    ]
    if extra:
        rows.extend(extra)
    return _table(["Métrica", "Valor"], rows, fmt)


def _cross_cost_table(res: dict, fmt: str) -> str:
    def row(tag, label, comp):
        if comp is None:
            return None
        ra = comp["routes_any_violation"]
        tot = comp["total_routes"]
        rate = 100.0 * ra / tot if tot else 0.0
        return [label, _clp(comp["eval_cost"]), f"{ra} / {tot}", _pct(rate)]
    rows = [r for r in [
        row("A", "(A) Base (miope) / tiempos estáticos", res.get("A")),
        row("B", "(B) Base (miope) / tiempos XGBoost", res.get("B")),
        row("C", "(C) Final (ALNS+TD) / tiempos XGBoost", res.get("C")),
    ] if r is not None]
    return _table(["Escenario", "Costo (CLP)", "Rutas c/ violación", "%"], rows, fmt)


def _cross_detail_table(res: dict, fmt: str) -> str:
    def row(label, comp):
        if comp is None:
            return None
        t = comp["totals"]
        rw = comp["per_constraint_routes"]
        def cell(c, unit_s=True):
            mag = _sec(t[c]) if unit_s else f"{t[c]:.0f}"
            return f"{mag} ({rw[c]})"
        return [label, cell("q", False), cell("r"), cell("d"), cell("t"), cell("u", False)]
    rows = [r for r in [
        row("(B) Base / XGBoost", res.get("B")),
        row("(C) Final / XGBoost", res.get("C")),
    ] if r is not None]
    headers = ["Escenario", "q (uds)", "r (s)", "d (s)", "t (s)", "u (pares)"]
    return _table(headers, rows, fmt)


def _instance_section(res: dict, fmt: str) -> str:
    label = res.get("label", res["instance"])
    parts = [_h(f"Instancia {label}", 2, fmt), ""]

    # Caso base
    if "base_kpis" in res:
        parts += [_h("Caso base — heurística constructiva miope", 3, fmt), "",
                  _solution_table(res["base_kpis"], fmt), ""]
    else:
        parts += [_b("Caso base no disponible (falta el archivo de solución).", fmt), ""]

    # Modelo final
    if "final_kpis" in res:
        meta = res.get("final_meta", {})
        extra = []
        if meta.get("iteraciones") is not None:
            extra.append(["Iteraciones ALNS", _int(meta.get("iteraciones"))])
        if meta.get("tiempo_s") is not None:
            extra.append(["Tiempo de cómputo (s)", f"{meta['tiempo_s']:,.0f}"])
        if "improvement" in res:
            imp = res["improvement"]
            extra.append(["Mejora de costo vs caso base", _pct(imp["cost_pct"]) + f"  ({_clp(imp['cost_abs'])} CLP)"])
            extra.append(["Reducción de flota vs caso base", f"{-imp['vehicles_delta']} vehículos ({_pct(imp['vehicles_pct'])})"])
        strict = meta.get("strict_feasible")
        feas = meta.get("feasible_found")
        if strict is not None:
            extra.append(["Factibilidad", ("estricta" if strict else f"relajada (r_tol={meta.get('r_tolerance')}s)")])
        if feas is False:
            extra.append(["Estado", "NO se encontró solución estrictamente factible"])
        title = "Modelo final — ALNS + Time-Dependency (XGBoost)"
        parts += [_h(title, 3, fmt), "", _solution_table(res["final_kpis"], fmt, extra), ""]
    else:
        parts += [_b("Modelo final no disponible (falta el archivo de solución).", fmt), ""]

    # Evaluación cruzada
    if res.get("xgb_ok") and ("B" in res or "C" in res):
        parts += [_h("Evaluación cruzada — robustez bajo tiempos reales (XGBoost)", 3, fmt), "",
                  _cross_cost_table(res, fmt), "",
                  _b("Desglose de violaciones bajo tiempos XGBoost (magnitud total; entre paréntesis: nº de rutas afectadas):", fmt), "",
                  _cross_detail_table(res, fmt), ""]
        if "degradation" in res:
            parts.append(f"- Rutas del plan base que se vuelven infactibles al pasar a tiempos reales: "
                         f"+{res['degradation']}.")
        if "saving" in res:
            parts.append(f"- Robustez del modelo TD: {res['saving']} rutas infactibles menos que el plan base "
                         f"bajo tiempos reales ({_pct(res.get('saving_pct'))} de reducción).")
        parts.append("")
    elif res.get("xgb_ok") is False:
        parts += [_b(f"Evaluación cruzada no disponible: {res.get('xgb_error', 'XGBoost no se pudo activar')}.", fmt), ""]

    return "\n".join(parts)


def _summary_section(results: list[dict], fmt: str) -> str:
    headers = ["Instancia", "Caso base (CLP)", "Modelo final (CLP)", "Mejora costo",
               "Veh. base→final", "Cumpl. final (real)"]
    rows = []
    for res in results:
        label = res.get("label", res["instance"])
        bk = res.get("base_kpis")
        fk = res.get("final_kpis")
        imp = res.get("improvement", {})
        comp_c = res.get("C")
        base_cost = _clp(bk["total_cost"]) if bk else "—"
        final_cost = _clp(fk["total_cost"]) if fk else "—"
        mejora = _pct(imp.get("cost_pct")) if imp else "—"
        veh = (f"{bk['n_vehicles']}→{fk['n_vehicles']}" if (bk and fk) else "—")
        cumpl = (_pct(comp_c["route_compliance_rate"] * 100) if comp_c else "—")
        rows.append([label, base_cost, final_cost, mejora, veh, cumpl])
    return _table(headers, rows, fmt)


def build_report(results: list[dict], params: dict, fmt: str = "md") -> str:
    """Construye el reporte completo. ``fmt`` ∈ {"md", "txt"}."""
    parts = [_h("Reporte de Resultados — TD-HDARP", 1, fmt), ""]
    parts.append(f"Generado: {params.get('date', 's/f')}")
    parts.append("")
    parts.append(_b("Configuración del modelo final:", fmt) +
                 f" factibilidad {'estricta' if params.get('strict', True) else 'relajada'}"
                 f" (r_tol={params.get('r_tolerance', 0.0)} s), seed={params.get('seed', '—')},"
                 f" límite de tiempo={params.get('time_limit', '—')} s.")
    parts.append("")

    parts += [_h("Resumen ejecutivo", 2, fmt), "", _summary_section(results, fmt), ""]

    for res in results:
        parts.append(_instance_section(res, fmt))

    # Notas metodológicas
    parts += [_h("Notas metodológicas", 2, fmt), ""]
    notes = [
        "Caso base = heurística constructiva miope (greedy factible bajo tiempos estáticos del "
        "proveedor); es la solución que un planificador podría obtener sin un optimizador.",
        "Modelo final = ALNS con tiempos dependientes (XGBoost), partiendo del constructor "
        "aleatorizado de Pilati y reparando la infactibilidad vía penalizaciones dinámicas.",
        "Tasa de cumplimiento de restricciones = fracción de rutas que satisfacen TODAS las "
        "restricciones duras (capacidad q, ride-time r, espera/adelanto d, ventana t, sindical u).",
        "El costo (fijo + variable por distancia) no depende de los tiempos de viaje, por lo que "
        "el costo del caso base y del modelo final son directamente comparables.",
        "Escenarios cruzados: (A) plan base / tiempos estáticos; (B) plan base / tiempos XGBoost "
        "(condiciones reales); (C) plan final TD / tiempos XGBoost. B−C mide el valor de robustez del TD.",
    ]
    parts += [("\n".join(f"- {n}" for n in notes))]
    return "\n".join(parts) + "\n"
