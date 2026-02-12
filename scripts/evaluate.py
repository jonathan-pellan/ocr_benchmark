"""
evaluate.py – Évaluation page par page entre prédiction et ground-truth.

Approche en deux étapes par page :
    1. Texte global : CER/WER sur le Markdown avec formules/tableaux remplacés
       par des placeholders <<FORMULA>> et <<TABLE>>.
    2. Éléments spéciaux : NED sur les formules et TEDS sur les tableaux,
       appariés par position (1ère formule ref ↔ 1ère formule pred, etc.).

Formats d'entrée :
    - Ground truth : fichiers page_001.md, page_002.md, ... dans un dossier
    - Prédictions  : fichier JSON unique par document contenant :
        {
            "doc_id": "...",
            "metadata": {...},
            "pages": [
                {"page_index": 0, "text": "...", "metadata": {...}},
                ...
            ]
        }
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

from scripts.parse_md import parse_page, ParsedPage
from scripts.metrics import compute_cer, compute_wer, compute_prf, ned, teds, markdown_table_to_html


# ──────────────────────────────────────────────
# 1.  Structures de résultats
# ──────────────────────────────────────────────

@dataclass
class FormulaResult:
    """Résultat de comparaison d'une paire de formules."""
    index: int              # position dans la page (0-based)
    formula_type: str       # "inline" ou "display" (côté ref)
    ref_content: str
    pred_content: str
    ned: float
    similarity: float
    status: str = "matched"  # matched | missing | extra

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TableResult:
    """Résultat de comparaison d'une paire de tableaux."""
    index: int
    ref_format: str         # "markdown" ou "html" (côté ref)
    pred_format: str        # "markdown" ou "html" (côté pred)
    ref_content: str
    pred_content: str
    teds_score: float
    status: str = "matched"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PageResult:
    """Résultat d'évaluation pour une seule page."""
    page_index: int
    cer: float
    wer: float
    char_precision: float = 0.0
    char_recall: float = 0.0
    char_f1: float = 0.0
    word_precision: float = 0.0
    word_recall: float = 0.0
    word_f1: float = 0.0
    cer_details: dict[str, int] = field(default_factory=dict)
    wer_details: dict[str, int] = field(default_factory=dict)
    formula_results: list[FormulaResult] = field(default_factory=list)
    table_results: list[TableResult] = field(default_factory=list)
    mean_formula_ned: float | None = None
    mean_formula_similarity: float | None = None
    mean_teds: float | None = None
    status: str = "matched"  # matched | missing_in_pred | extra_in_pred

    def to_dict(self) -> dict:
        d = asdict(self)
        d["formula_results"] = [f.to_dict() for f in self.formula_results]
        d["table_results"] = [t.to_dict() for t in self.table_results]
        return d


@dataclass
class DocumentResult:
    """Résultat d'évaluation pour un document complet."""
    doc_name: str
    tool_name: str
    page_results: list[PageResult] = field(default_factory=list)
    summary: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "doc_name": self.doc_name,
            "tool_name": self.tool_name,
            "page_results": [p.to_dict() for p in self.page_results],
            "summary": self.summary,
        }


# ──────────────────────────────────────────────
# 2.  Évaluation des formules (par position)
# ──────────────────────────────────────────────

def _evaluate_formulas(
    ref_formulas: list[tuple[str, str]],
    pred_formulas: list[tuple[str, str]],
) -> list[FormulaResult]:
    """Apparie les formules par position et calcule le NED."""
    results: list[FormulaResult] = []
    n_ref = len(ref_formulas)
    n_pred = len(pred_formulas)
    n_common = min(n_ref, n_pred)

    for i in range(n_common):
        ref_type, ref_content = ref_formulas[i]
        pred_type, pred_content = pred_formulas[i]
        n = ned(pred_content, ref_content)
        results.append(FormulaResult(
            index=i,
            formula_type=ref_type,
            ref_content=ref_content[:200],
            pred_content=pred_content[:200],
            ned=n,
            similarity=1.0 - n,
            status="matched",
        ))

    # Formules manquantes (dans ref mais pas dans pred)
    for i in range(n_common, n_ref):
        ref_type, ref_content = ref_formulas[i]
        results.append(FormulaResult(
            index=i,
            formula_type=ref_type,
            ref_content=ref_content[:200],
            pred_content="",
            ned=1.0,
            similarity=0.0,
            status="missing",
        ))

    # Formules extra (dans pred mais pas dans ref)
    for i in range(n_common, n_pred):
        pred_type, pred_content = pred_formulas[i]
        results.append(FormulaResult(
            index=i,
            formula_type=pred_type,
            ref_content="",
            pred_content=pred_content[:200],
            ned=1.0,
            similarity=0.0,
            status="extra",
        ))

    return results


# ──────────────────────────────────────────────
# 3.  Évaluation des tableaux (par position)
# ──────────────────────────────────────────────

def _to_html(fmt: str, content: str) -> str:
    """Convertit un tableau en HTML pour le calcul TEDS."""
    if fmt == "html" or "<table" in content.lower():
        return content
    return markdown_table_to_html(content)


def _evaluate_tables(
    ref_tables: list[tuple[str, str]],
    pred_tables: list[tuple[str, str]],
) -> list[TableResult]:
    """Apparie les tableaux par position et calcule le TEDS."""
    results: list[TableResult] = []
    n_ref = len(ref_tables)
    n_pred = len(pred_tables)
    n_common = min(n_ref, n_pred)

    for i in range(n_common):
        ref_fmt, ref_content = ref_tables[i]
        pred_fmt, pred_content = pred_tables[i]
        ref_html = _to_html(ref_fmt, ref_content)
        pred_html = _to_html(pred_fmt, pred_content)
        t = teds(pred_html, ref_html)
        results.append(TableResult(
            index=i,
            ref_format=ref_fmt,
            pred_format=pred_fmt,
            ref_content=ref_content[:200],
            pred_content=pred_content[:200],
            teds_score=t,
            status="matched",
        ))

    for i in range(n_common, n_ref):
        ref_fmt, ref_content = ref_tables[i]
        results.append(TableResult(
            index=i, ref_format=ref_fmt, pred_format="",
            ref_content=ref_content[:200], pred_content="",
            teds_score=0.0, status="missing",
        ))

    for i in range(n_common, n_pred):
        pred_fmt, pred_content = pred_tables[i]
        results.append(TableResult(
            index=i, ref_format="", pred_format=pred_fmt,
            ref_content="", pred_content=pred_content[:200],
            teds_score=0.0, status="extra",
        ))

    return results


# ──────────────────────────────────────────────
# 4.  Évaluation d'une page
# ──────────────────────────────────────────────

def evaluate_page(
    ref_md: str,
    pred_md: str,
    page_index: int,
) -> PageResult:
    """Évalue une page : CER/WER sur texte avec placeholders + NED/TEDS séparés."""
    ref_parsed = parse_page(ref_md)
    pred_parsed = parse_page(pred_md)

    # 1. CER/WER sur le texte avec placeholders
    cer_out = compute_cer(pred_parsed.text, ref_parsed.text)
    wer_out = compute_wer(pred_parsed.text, ref_parsed.text)

    # 2. Précision / Rappel / F1 (niveau caractère et mot)
    char_prf = compute_prf(**{k: v for k, v in cer_out.items() if k != "cer"})
    word_prf = compute_prf(**{k: v for k, v in wer_out.items() if k != "wer"})

    # 3. Formules
    formula_results = _evaluate_formulas(ref_parsed.formulas, pred_parsed.formulas)
    matched_formulas = [f for f in formula_results if f.status == "matched"]
    mean_ned = (
        sum(f.ned for f in matched_formulas) / len(matched_formulas)
        if matched_formulas else None
    )
    mean_sim = (
        sum(f.similarity for f in matched_formulas) / len(matched_formulas)
        if matched_formulas else None
    )

    # 3. Tableaux
    table_results = _evaluate_tables(ref_parsed.tables, pred_parsed.tables)
    matched_tables = [t for t in table_results if t.status == "matched"]
    mean_teds = (
        sum(t.teds_score for t in matched_tables) / len(matched_tables)
        if matched_tables else None
    )

    return PageResult(
        page_index=page_index,
        cer=cer_out["cer"],
        wer=wer_out["wer"],
        char_precision=char_prf["precision"],
        char_recall=char_prf["recall"],
        char_f1=char_prf["f1"],
        word_precision=word_prf["precision"],
        word_recall=word_prf["recall"],
        word_f1=word_prf["f1"],
        cer_details={k: v for k, v in cer_out.items() if k != "cer"},
        wer_details={k: v for k, v in wer_out.items() if k != "wer"},
        formula_results=formula_results,
        table_results=table_results,
        mean_formula_ned=mean_ned,
        mean_formula_similarity=mean_sim,
        mean_teds=mean_teds,
        status="matched",
    )


# ──────────────────────────────────────────────
# 5.  Chargement des fichiers
# ──────────────────────────────────────────────

def _load_gt_pages(gt_dir: Path) -> dict[int, str]:
    """Charge les pages GT depuis un dossier de fichiers .md.

    Fichiers attendus : page_001.md, page_002.md, ... ou page_1.md, page_2.md, ...
    Le numéro est extrait du nom de fichier.

    Returns:
        {page_index_0based: contenu_markdown}
    """
    pages: dict[int, str] = {}
    for f in sorted(gt_dir.glob("page_*.md")):
        # Extraire le numéro : page_001.md → 1, page_1.md → 1
        num_str = f.stem.replace("page_", "").lstrip("0") or "0"
        page_num = int(num_str)  # 1-based dans le nom de fichier
        page_index = page_num - 1  # → 0-based
        pages[page_index] = f.read_text(encoding="utf-8")
    return pages


def _load_pred_pages(pred_path: Path) -> tuple[dict[int, str], dict]:
    """Charge les pages prédiction depuis un fichier JSON.

    Returns:
        ({page_index: markdown_text}, metadata_dict)
    """
    with open(pred_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    metadata = data.get("metadata", {})
    pages: dict[int, str] = {}
    for page in data.get("pages", []):
        idx = page["page_index"]
        pages[idx] = page.get("text", "")

    return pages, metadata


# ──────────────────────────────────────────────
# 6.  Évaluation d'un document complet
# ──────────────────────────────────────────────

def evaluate_document(
    pred_path: str | Path,
    gt_dir: str | Path,
    tool_name: str = "",
    doc_name: str = "",
) -> DocumentResult:
    """Évalue toutes les pages d'un document.

    Args:
        pred_path: chemin vers le JSON de prédiction
        gt_dir:    dossier contenant les page_XXX.md de ground-truth
        tool_name: nom de l'outil OCR
        doc_name:  identifiant du document
    """
    pred_path = Path(pred_path)
    gt_dir = Path(gt_dir)

    gt_pages = _load_gt_pages(gt_dir)
    pred_pages, pred_metadata = _load_pred_pages(pred_path)

    if not doc_name:
        doc_name = gt_dir.name
    if not tool_name:
        tool_name = pred_path.parent.name

    all_indices = sorted(set(gt_pages.keys()) | set(pred_pages.keys()))

    page_results: list[PageResult] = []

    for idx in all_indices:
        ref_md = gt_pages.get(idx)
        pred_md = pred_pages.get(idx)

        if ref_md is not None and pred_md is not None:
            pr = evaluate_page(ref_md, pred_md, idx)

        elif ref_md is not None:
            # Page manquante dans la prédiction
            pr = PageResult(
                page_index=idx,
                cer=1.0, wer=1.0,
                status="missing_in_pred",
            )

        else:
            # Page extra dans la prédiction
            pr = PageResult(
                page_index=idx,
                cer=1.0, wer=1.0,
                status="extra_in_pred",
            )

        page_results.append(pr)

    summary = _compute_summary(page_results)

    return DocumentResult(
        doc_name=doc_name,
        tool_name=tool_name,
        page_results=page_results,
        summary=summary,
    )


# ──────────────────────────────────────────────
# 7.  Résumé intra-document
# ──────────────────────────────────────────────

def _compute_summary(page_results: list[PageResult]) -> dict[str, float]:
    """Calcule les métriques moyennes pour un document."""
    if not page_results:
        return {}

    matched_pages = [p for p in page_results if p.status == "matched"]
    n_pages = len(matched_pages)

    summary: dict[str, float] = {
        "n_pages_total": len(page_results),
        "n_pages_matched": n_pages,
        "n_pages_missing": sum(1 for p in page_results if p.status == "missing_in_pred"),
        "n_pages_extra": sum(1 for p in page_results if p.status == "extra_in_pred"),
    }

    if n_pages > 0:
        summary["mean_cer"] = sum(p.cer for p in matched_pages) / n_pages
        summary["mean_wer"] = sum(p.wer for p in matched_pages) / n_pages
        summary["mean_char_precision"] = sum(p.char_precision for p in matched_pages) / n_pages
        summary["mean_char_recall"] = sum(p.char_recall for p in matched_pages) / n_pages
        summary["mean_char_f1"] = sum(p.char_f1 for p in matched_pages) / n_pages
        summary["mean_word_precision"] = sum(p.word_precision for p in matched_pages) / n_pages
        summary["mean_word_recall"] = sum(p.word_recall for p in matched_pages) / n_pages
        summary["mean_word_f1"] = sum(p.word_f1 for p in matched_pages) / n_pages

    # Formules (sur toutes les pages matchées)
    all_formula_neds = [
        f.ned for p in matched_pages
        for f in p.formula_results if f.status == "matched"
    ]
    n_formulas_missing = sum(
        1 for p in matched_pages
        for f in p.formula_results if f.status == "missing"
    )
    n_formulas_extra = sum(
        1 for p in matched_pages
        for f in p.formula_results if f.status == "extra"
    )
    summary["n_formulas_matched"] = len(all_formula_neds)
    summary["n_formulas_missing"] = n_formulas_missing
    summary["n_formulas_extra"] = n_formulas_extra
    if all_formula_neds:
        summary["mean_formula_ned"] = sum(all_formula_neds) / len(all_formula_neds)
        summary["mean_formula_similarity"] = 1.0 - summary["mean_formula_ned"]

    # Tableaux
    all_teds = [
        t.teds_score for p in matched_pages
        for t in p.table_results if t.status == "matched"
    ]
    n_tables_missing = sum(
        1 for p in matched_pages
        for t in p.table_results if t.status == "missing"
    )
    n_tables_extra = sum(
        1 for p in matched_pages
        for t in p.table_results if t.status == "extra"
    )
    summary["n_tables_matched"] = len(all_teds)
    summary["n_tables_missing"] = n_tables_missing
    summary["n_tables_extra"] = n_tables_extra
    if all_teds:
        summary["mean_teds"] = sum(all_teds) / len(all_teds)

    return summary


# ──────────────────────────────────────────────
# 8.  Point d'entrée rapide
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python evaluate.py <pred.json> <gt_dir/>")
        sys.exit(1)

    result = evaluate_document(
        pred_path=sys.argv[1],
        gt_dir=sys.argv[2],
        tool_name=sys.argv[3] if len(sys.argv) > 3 else "",
        doc_name=sys.argv[4] if len(sys.argv) > 4 else "",
    )

    print(json.dumps(result.to_dict(), indent=4, ensure_ascii=False))