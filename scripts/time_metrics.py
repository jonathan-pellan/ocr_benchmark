"""
timing.py – Analyse des temps de traitement par outil, document et page.

Lit les fichiers JSON de prédiction et extrait les métadonnées temporelles.
Détecte automatiquement si un outil a fonctionné en mode document complet
(toutes les pages ont la même durée) ou en batch par page (durées variables).

Sorties :
    - timing_by_tool.csv        : résumé par outil (total, moyenne, médiane, etc.)
    - timing_by_document.csv    : détail par outil × document
    - timing_by_page.csv        : détail par outil × document × page
    - timing_summary.json       : tout en JSON

Usage :
    python timing.py [--pred-dir PRED_DIR] [--output-dir OUTPUT_DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path


# ──────────────────────────────────────────────
# 1.  Structures
# ──────────────────────────────────────────────

@dataclass
class PageTiming:
    page_index: int
    duration_s: float


@dataclass
class DocumentTiming:
    doc_name: str
    tool_name: str
    n_pages: int
    doc_duration_s: float | None       # durée document (metadata document)
    page_durations: list[PageTiming] = field(default_factory=list)
    processing_mode: str = ""          # "document" | "page_batch"

    @property
    def total_page_duration_s(self) -> float:
        return sum(p.duration_s for p in self.page_durations)

    @property
    def mean_page_duration_s(self) -> float:
        if not self.page_durations:
            return 0.0
        return self.total_page_duration_s / len(self.page_durations)

    @property
    def median_page_duration_s(self) -> float:
        if not self.page_durations:
            return 0.0
        return statistics.median(p.duration_s for p in self.page_durations)

    @property
    def std_page_duration_s(self) -> float:
        if len(self.page_durations) < 2:
            return 0.0
        return statistics.stdev(p.duration_s for p in self.page_durations)


@dataclass
class ToolTiming:
    tool_name: str
    documents: list[DocumentTiming] = field(default_factory=list)
    processing_mode: str = ""

    @property
    def n_documents(self) -> int:
        return len(self.documents)

    @property
    def total_pages(self) -> int:
        return sum(d.n_pages for d in self.documents)

    @property
    def total_duration_s(self) -> float:
        return sum(
            d.doc_duration_s if d.doc_duration_s is not None else d.total_page_duration_s
            for d in self.documents
        )

    @property
    def mean_page_duration_s(self) -> float:
        all_durations = [p.duration_s for d in self.documents for p in d.page_durations]
        if not all_durations:
            return 0.0
        return sum(all_durations) / len(all_durations)

    @property
    def median_page_duration_s(self) -> float:
        all_durations = [p.duration_s for d in self.documents for p in d.page_durations]
        if not all_durations:
            return 0.0
        return statistics.median(all_durations)


# ──────────────────────────────────────────────
# 2.  Chargement
# ──────────────────────────────────────────────

_TIME_KEYS = ["page_processing_time_ms", "file_processing_time_ms"]


def _extract_time(metadata: dict) -> float | None:
    """Cherche une valeur de durée dans un dict de metadata et convertit ms → s."""
    for key in _TIME_KEYS:
        if key in metadata:
            try:
                return float(metadata[key]) / 1000.0  # ms → s
            except (ValueError, TypeError):
                continue
    return None


def _detect_mode(page_durations: list[float]) -> str:
    """Détecte si les durées par page sont uniformes (mode document) ou variables (batch)."""
    if len(page_durations) < 2:
        return "unknown"
    # Si toutes les valeurs sont identiques (ou quasi — arrondi flottant)
    if all(abs(d - page_durations[0]) < 1e-3 for d in page_durations):
        return "document"
    return "page_batch"


def load_document_timing(pred_path: Path, tool_name: str) -> DocumentTiming:
    """Charge les informations temporelles depuis un fichier JSON de prédiction."""
    with open(pred_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    doc_name = data.get("doc_id", pred_path.stem)
    doc_metadata = data.get("metadata", {})
    doc_duration = _extract_time(doc_metadata)

    pages = data.get("pages", [])
    page_timings: list[PageTiming] = []

    for page in pages:
        page_meta = page.get("metadata", {})
        page_time = _extract_time(page_meta)
        if page_time is not None:
            page_timings.append(PageTiming(
                page_index=page.get("page_index", 0),
                duration_s=page_time,
            ))

    mode = _detect_mode([p.duration_s for p in page_timings]) if page_timings else "unknown"

    return DocumentTiming(
        doc_name=doc_name,
        tool_name=tool_name,
        n_pages=len(pages),
        doc_duration_s=doc_duration,
        page_durations=page_timings,
        processing_mode=mode,
    )


# ──────────────────────────────────────────────
# 3.  Analyse
# ──────────────────────────────────────────────

def analyze_timing(pred_dir: Path) -> list[ToolTiming]:
    """Analyse les temps de traitement pour tous les outils."""
    tool_dirs = sorted(d for d in pred_dir.iterdir() if d.is_dir())
    results: list[ToolTiming] = []

    for tool_dir in tool_dirs:
        tool_name = tool_dir.name
        docs: list[DocumentTiming] = []

        for pred_file in sorted(tool_dir.glob("*.json")):
            dt = load_document_timing(pred_file, tool_name)
            docs.append(dt)

        if not docs:
            continue

        # Mode de l'outil = mode majoritaire parmi les documents
        modes = [d.processing_mode for d in docs if d.processing_mode != "unknown"]
        tool_mode = max(set(modes), key=modes.count) if modes else "unknown"

        results.append(ToolTiming(
            tool_name=tool_name,
            documents=docs,
            processing_mode=tool_mode,
        ))

    return results


# ──────────────────────────────────────────────
# 4.  Export
# ──────────────────────────────────────────────

def export_by_tool_csv(tools: list[ToolTiming], path: Path) -> None:
    """Résumé par outil."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "outil", "mode", "n_documents", "n_pages",
            "total_duration_s", "mean_page_s", "median_page_s",
        ])
        for t in tools:
            writer.writerow([
                t.tool_name, t.processing_mode, t.n_documents, t.total_pages,
                round(t.total_duration_s, 3),
                round(t.mean_page_duration_s, 3),
                round(t.median_page_duration_s, 3),
            ])


def export_by_document_csv(tools: list[ToolTiming], path: Path) -> None:
    """Détail par outil × document."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "outil", "document", "mode", "n_pages",
            "doc_duration_s", "total_page_duration_s",
            "mean_page_s", "median_page_s", "std_page_s",
        ])
        for t in tools:
            for d in t.documents:
                writer.writerow([
                    t.tool_name, d.doc_name, d.processing_mode, d.n_pages,
                    round(d.doc_duration_s, 3) if d.doc_duration_s is not None else "",
                    round(d.total_page_duration_s, 3),
                    round(d.mean_page_duration_s, 3),
                    round(d.median_page_duration_s, 3),
                    round(d.std_page_duration_s, 3),
                ])


def export_by_page_csv(tools: list[ToolTiming], path: Path) -> None:
    """Détail par outil × document × page."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["outil", "document", "page_index", "duration_s"])
        for t in tools:
            for d in t.documents:
                for p in d.page_durations:
                    writer.writerow([
                        t.tool_name, d.doc_name, p.page_index,
                        round(p.duration_s, 3),
                    ])


def export_summary_json(tools: list[ToolTiming], path: Path) -> None:
    """Export JSON complet."""
    data = []
    for t in tools:
        tool_data = {
            "tool_name": t.tool_name,
            "processing_mode": t.processing_mode,
            "n_documents": t.n_documents,
            "total_pages": t.total_pages,
            "total_duration_s": round(t.total_duration_s, 3),
            "mean_page_duration_s": round(t.mean_page_duration_s, 3),
            "median_page_duration_s": round(t.median_page_duration_s, 3),
            "documents": [],
        }
        for d in t.documents:
            doc_data = {
                "doc_name": d.doc_name,
                "processing_mode": d.processing_mode,
                "n_pages": d.n_pages,
                "doc_duration_s": round(d.doc_duration_s, 3) if d.doc_duration_s is not None else None,
                "total_page_duration_s": round(d.total_page_duration_s, 3),
                "mean_page_duration_s": round(d.mean_page_duration_s, 3),
                "median_page_duration_s": round(d.median_page_duration_s, 3),
                "std_page_duration_s": round(d.std_page_duration_s, 3),
                "pages": [
                    {"page_index": p.page_index, "duration_s": round(p.duration_s, 3)}
                    for p in d.page_durations
                ],
            }
            tool_data["documents"].append(doc_data)
        data.append(tool_data)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ──────────────────────────────────────────────
# 5.  Affichage console
# ──────────────────────────────────────────────

def print_summary(tools: list[ToolTiming]) -> None:
    """Affiche un résumé dans la console."""
    print("=" * 90)
    print("TEMPS DE TRAITEMENT PAR OUTIL")
    print("=" * 90)

    header = (f"{'Outil':20s} {'Mode':>12s} {'Docs':>5s} {'Pages':>6s}"
              f" {'Total (s)':>10s} {'Moy/page':>10s} {'Méd/page':>10s}")
    print(header)
    print("-" * len(header))

    for t in tools:
        print(f"{t.tool_name:20s} {t.processing_mode:>12s} {t.n_documents:>5d} {t.total_pages:>6d}"
              f" {t.total_duration_s:>10.2f} {t.mean_page_duration_s:>10.3f}"
              f" {t.median_page_duration_s:>10.3f}")
    print()


# ──────────────────────────────────────────────
# 6.  Point d'entrée
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Analyse des temps de traitement OCR"
    )
    parser.add_argument(
        "--pred-dir", type=Path, default=Path("outputs/ocr"),
        help="Dossier prédictions OCR (défaut: outputs/ocr)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results"),
        help="Dossier de sortie (défaut: results)",
    )
    args = parser.parse_args()

    if not args.pred_dir.exists():
        print(f"[ERROR] Dossier introuvable : {args.pred_dir}")
        sys.exit(1)

    print(f"[INFO] Analyse des temps de traitement dans {args.pred_dir}\n")
    tools = analyze_timing(args.pred_dir)

    if not tools:
        print("[ERROR] Aucun outil trouvé.")
        sys.exit(1)

    print_summary(tools)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    export_by_tool_csv(tools, args.output_dir / "time_by_tool.csv")
    export_by_document_csv(tools, args.output_dir / "time_by_document.csv")
    export_by_page_csv(tools, args.output_dir / "time_by_page.csv")
    export_summary_json(tools, args.output_dir / "time_summary.json")

    print("[INFO] Export :")
    print(f"   → {args.output_dir / 'time_by_tool.csv'}")
    print(f"   → {args.output_dir / 'time_by_document.csv'}")
    print(f"   → {args.output_dir / 'time_by_page.csv'}")
    print(f"   → {args.output_dir / 'time_summary.json'}")


if __name__ == "__main__":
    main()