"""
main.py – Point d'entrée du pipeline d'évaluation du benchmark OCR.

Arborescence attendue :

    data/gt/                               ← ground-truth (Markdown par page)
    ├── arxiv_article/
    │   ├── page_001.md
    │   ├── page_002.md
    │   └── ...
    ├── doc_metier/
    │   ├── page_001.md
    │   └── ...
    └── ...

    outputs/ocr/                           ← prédictions OCR (JSON par outil)
    ├── marker/
    │   ├── arxiv_article.json
    │   ├── doc_metier.json
    │   └── ...
    ├── docling/
    │   └── ...
    └── ...

Chaque JSON de prédiction contient :
    {
        "doc_id": "...",
        "metadata": {...},
        "pages": [{"page_index": 0, "text": "...", "metadata": {...}}, ...]
    }

Le matching GT ↔ pred se fait par nom de dossier GT (stem) ↔ nom du JSON pred (stem).

Usage :
    python main.py [--gt-dir GT_DIR] [--pred-dir PRED_DIR] [--output-dir OUTPUT_DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts.evaluate import evaluate_document, DocumentResult
from scripts.aggregate import (
    BenchmarkResults,
    export_global_csv,
    export_by_document_csv,
    export_full_json,
)


def discover_files(
    gt_dir: Path,
    pred_dir: Path,
) -> list[tuple[str, str, Path, Path]]:
    """Découvre les paires (tool, doc, pred_path, gt_doc_dir).

    Returns:
        Liste de tuples (tool_name, doc_name, pred_json_path, gt_doc_dir)
    """
    if not gt_dir.exists():
        print(f"[ERROR] Dossier ground-truth introuvable : {gt_dir}")
        sys.exit(1)
    if not pred_dir.exists():
        print(f"[ERROR] Dossier prédictions introuvable : {pred_dir}")
        sys.exit(1)

    # GT : sous-dossiers contenant des page_XXX.md
    gt_docs: dict[str, Path] = {}
    for d in sorted(gt_dir.iterdir()):
        if d.is_dir() and list(d.glob("page_*.md")):
            gt_docs[d.name] = d

    if not gt_docs:
        print(f"[ERROR] Aucun dossier GT avec page_*.md dans {gt_dir}")
        sys.exit(1)

    n_pages = {name: len(list(d.glob("page_*.md"))) for name, d in gt_docs.items()}
    print(f"   Ground-truth : {len(gt_docs)} document(s)")
    for name, d in sorted(gt_docs.items()):
        print(f"      • {name} ({n_pages[name]} pages)")

    # Outils : sous-dossiers de pred_dir
    tool_dirs = sorted(d for d in pred_dir.iterdir() if d.is_dir())
    if not tool_dirs:
        print(f"[ERROR] Aucun sous-dossier d'outil dans {pred_dir}")
        sys.exit(1)

    print(f"   Outils       : {', '.join(d.name for d in tool_dirs)}")

    # Construire les paires
    pairs = []
    for tool_dir in tool_dirs:
        tool_name = tool_dir.name
        for pred_file in sorted(tool_dir.glob("*.json")):
            doc_name = pred_file.stem
            if doc_name in gt_docs:
                pairs.append((tool_name, doc_name, pred_file, gt_docs[doc_name]))
            else:
                print(f"   [WARNING]  {tool_name}/{pred_file.name} : pas de GT, ignoré.")

    return pairs


def run_benchmark(gt_dir: Path, pred_dir: Path, output_dir: Path) -> None:
    """Exécute le benchmark complet."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Découverte des fichiers...\n")
    pairs = discover_files(gt_dir, pred_dir)
    print(f"\n   → {len(pairs)} paire(s) à évaluer\n")

    if not pairs:
        print("[ERROR] Rien à évaluer.")
        sys.exit(1)

    # Évaluation
    doc_results: list[DocumentResult] = []
    for tool_name, doc_name, pred_path, gt_doc_dir in pairs:
        print(f"   🔍 {tool_name:15s} × {doc_name}")
        result = evaluate_document(pred_path, gt_doc_dir, tool_name, doc_name)
        doc_results.append(result)

        # Affichage rapide
        s = result.summary
        parts = []
        if "mean_cer" in s:
            parts.append(f"CER={s['mean_cer']:.4f}")
        if "mean_wer" in s:
            parts.append(f"WER={s['mean_wer']:.4f}")
        if "mean_formula_similarity" in s:
            parts.append(f"Formula_sim={s['mean_formula_similarity']:.4f}")
        if "mean_teds" in s:
            parts.append(f"TEDS={s['mean_teds']:.4f}")
        print(f"      {' | '.join(parts)}")

    print(f"\nÉvaluation terminée ({len(doc_results)} évaluations)\n")

    # Agrégation & export
    bench = BenchmarkResults(doc_results=doc_results)

    print("Export des résultats...")

    export_full_json(bench, output_dir / "results_full.json")
    print(f"   → {output_dir / 'results_full.json'}")

    export_global_csv(bench, output_dir / "scores_global.csv")
    print(f"   → {output_dir / 'scores_global.csv'}")

    export_by_document_csv(bench, output_dir / "scores_by_document.csv")
    print(f"   → {output_dir / 'scores_by_document.csv'}")

    # Tableau global
    print("\n" + "=" * 80)
    print("SCORES GLOBAUX PAR OUTIL")
    print("=" * 80)
    scores = bench.global_scores()
    all_metrics = sorted({m for s in scores.values() for m in s})
    header = f"{'Outil':20s}" + "".join(f"{m:>20s}" for m in all_metrics)
    print(header)
    print("-" * len(header))
    for tool in sorted(scores):
        row = f"{tool:20s}" + "".join(
            f"{scores[tool].get(m, 0):>20.4f}" for m in all_metrics
        )
        print(row)
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline d'évaluation du benchmark OCR (page-level)"
    )
    parser.add_argument(
        "--gt-dir", type=Path, default=Path("data/gt"),
        help="Dossier ground-truth (défaut: data/gt)",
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

    run_benchmark(args.gt_dir, args.pred_dir, args.output_dir)


if __name__ == "__main__":
    main()