"""Generación de reportes de resultados del TD-HDARP (KPIs, cumplimiento, cross-eval)."""

from src.reports.cross_eval import evaluate_instance
from src.reports.kpis import (
    CONSTRAINT_LABELS,
    compliance_breakdown,
    improvement_vs_base,
    solution_kpis,
)
from src.reports.render import build_report

__all__ = [
    "CONSTRAINT_LABELS",
    "compliance_breakdown",
    "solution_kpis",
    "improvement_vs_base",
    "evaluate_instance",
    "build_report",
]
