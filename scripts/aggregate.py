"""
aggregate.py – Agrégation des résultats du benchmark OCR.

Trois vues :
    - global_scores : {tool: {metric: mean}}
    - by_document   : {tool: {doc: {metric: value}}}
    - by_page       : détails complets par page (dans le JSON full)

Export : CSV (global, tool×doc) + JSON complet.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from scripts.evaluate import DocumentResult


# ──────────────────────────────────────────────
# 1.  Agrégation
# ──────────────────────────────────────────────

# Métriques principales à agréger
_MAIN_METRICS = [
    "mean_cer", "mean_wer",
    "mean_char_precision", "mean_char_recall", "mean_char_f1",
    "mean_word_precision", "mean_word_recall", "mean_word_f1",
    "mean_formula_ned", "mean_formula_similarity", "mean_teds",
]


@dataclass
class BenchmarkResults:
    """Conteneur pour tous les résultats du benchmark."""
    doc_results: list[DocumentResult]

    def global_scores(self) -> dict[str, dict[str, float]]:
        """Score moyen par outil (moyenne des documents)."""
        accum: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

        for dr in self.doc_results:
            for metric in _MAIN_METRICS:
                val = dr.summary.get(metric)
                if val is not None:
                    accum[dr.tool_name][metric].append(val)

        return {
            tool: {
                m: round(sum(vals) / len(vals), 4)
                for m, vals in metrics.items()
            }
            for tool, metrics in accum.items()
        }

    def by_document(self) -> dict[str, dict[str, dict[str, float]]]:
        """Scores par outil × document."""
        result: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)

        for dr in self.doc_results:
            doc_metrics: dict[str, float] = {}
            for metric in _MAIN_METRICS:
                val = dr.summary.get(metric)
                if val is not None:
                    doc_metrics[metric] = round(val, 4)

            # Ajouter les compteurs
            for key in ["n_pages_matched", "n_formulas_matched", "n_tables_matched",
                         "n_formulas_missing", "n_tables_missing"]:
                val = dr.summary.get(key)
                if val is not None:
                    doc_metrics[key] = val

            result[dr.tool_name][dr.doc_name] = doc_metrics

        return dict(result)


# ──────────────────────────────────────────────
# 2.  Export
# ──────────────────────────────────────────────

def export_global_csv(bench: BenchmarkResults, path: Path) -> None:
    """Export des scores globaux par outil en CSV."""
    scores = bench.global_scores()
    if not scores:
        return

    all_metrics = sorted({m for s in scores.values() for m in s})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["outil"] + all_metrics)
        for tool in sorted(scores):
            writer.writerow(
                [tool] + [scores[tool].get(m, "") for m in all_metrics]
            )


def export_by_document_csv(bench: BenchmarkResults, path: Path) -> None:
    """Export des scores par outil × document en CSV."""
    by_doc = bench.by_document()
    if not by_doc:
        return

    all_metrics = sorted({m for tools in by_doc.values() for docs in tools.values() for m in docs})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["outil", "document"] + all_metrics)
        for tool in sorted(by_doc):
            for doc in sorted(by_doc[tool]):
                writer.writerow(
                    [tool, doc] + [by_doc[tool][doc].get(m, "") for m in all_metrics]
                )


def export_full_json(bench: BenchmarkResults, path: Path) -> None:
    """Export JSON complet avec tous les détails."""
    data = {
        "global_scores": bench.global_scores(),
        "by_document": bench.by_document(),
        "documents": [dr.to_dict() for dr in bench.doc_results],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)