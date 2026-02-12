from __future__ import annotations

import re
from lxml import etree

import jiwer

# Transformations Jiwer pour le contexte OCR
#
# Pas de ToLowerCase() : on veut détecter les erreurs de casse
# Pas de RemovePuntuation() : la ponctuation doit aussi être bien détectée
# On normalise seulement les caractères considérés comme des espaces (multi-espaces, retours à la ligne, strip)

def _normalize_text(text: str) -> str:
    """Normalisation: whitespace = espace unique, strip."""
    return re.sub(r"\s+", " ", text).strip()

###########
# CER/WER #
###########

def compute_wer(pred: str, ref: str) -> dict[str, float | int]:
    """Métrique Word Error Rate (WER) avec des détail des opérations d'édition.
    
    Returns:
        dict : avec clés wer, substitutions, insertions, deletions, hits
    """
    ref_n = _normalize_text(ref)
    pred_n = _normalize_text(pred)
    if not ref_n and pred_n:
        return {"wer": 0.0, "substitutions": 0, "insertions": 0, "deletions": 0, "hits": 0}
    if not ref_n:
        n_words = len(pred_n.split())
        return {"wer": 1.0, "substitutions": 0, "insertions": n_words, "deletions": 0, "hits": 0}
    
    out = jiwer.process_words(
        reference=ref_n,
        hypothesis=pred_n
    )

    return {
        "wer": out.wer,
        "substitutions": out.substitutions,
        "insertions": out.insertions,
        "deletions": out.deletions,
        "hits": out.hits
    }

def compute_cer(pred: str, ref: str) -> dict[str, float | int]:
    """Métrique Character Error Rate avec détail des opération d'édition.
    
    Returns:
        dict : avec clés wer, substitutions, insertions, deletions, hits
    """
    ref_n = _normalize_text(ref)
    pred_n = _normalize_text(pred)
    if not ref_n and not pred_n:
        return {"cer": 0.0, "substitutions": 0, "insertions": 0, "deletions": 0, "hits": 0}
    if not ref_n:
        n_chars = len(pred_n.strip())
        return {"cer": 1.0, "substitutions": 0, "insertions": n_chars, "deletions": 0, "hits": 0}
    
    out = jiwer.process_characters(
        reference=ref_n,
        hypothesis=pred_n,
    )

    return {
        "cer": out.cer,
        "substitutions": out.substitutions,
        "insertions": out.insertions,
        "deletions": out.deletions,
        "hits": out.hits
    }

##############################################################
# NED (Normalized Edit Distance) pour formules mathématiques #
##############################################################

def _normalize_latex(tex: str) -> str:
    """
    Normalisation des formules LaTeX avant comparaison.
    """
    s = tex.strip()
    # Retrait des délimiteurs
    if s.startswith("$$") and s.endswith("$$"):
        s = s[2:-2]
    elif s.startswith("$") and s.endswith("$"):
        s = s[1:-1]
    # Retrait des commandes cosmétiques
    s = re.sub(r"\\(displaystyle|textstyle)\s*", "", s)
    # Normalisation espaces
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _levenshtein(s1: str, s2: str) -> int:
    """
    Distance de Levenshtein (fallback si rapidfuzz absent).
    """
    n, m = len(s1), len(s2)
    prev = list(range(m+1))
    curr = [0] * (m+1)
    for i in range(1, n+1):
        curr[0] = i
        for j in range(1, m+1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            curr[j] = min(prev[j]+1, curr[j-1] + 1, prev[j-1] + cost)
        prev, curr = curr, prev
    return prev[m]

try:
    from rapidfuzz.distance import Levenshtein as _rf_lev
    def _edit_distance(s1: str, s2: str) -> int:
        return _rf_lev.distance(s1, s2)
except ImportError:
    _edit_distance = _levenshtein

def ned(pred: str, ref: str) -> float:
    """Normalized Edit Distance sur chaînes LaTeX.
    
    Returns:
        distance (float) : Valeur allant de 0 (identique) à 1 (totalement différent)
    """
    pred_n = _normalize_latex(pred)
    ref_n = _normalize_latex(ref)
    max_len = max(len(pred_n), len(ref_n))
    if max_len == 0:
        return 0.0
    return _edit_distance(pred_n, ref_n) / max_len

##############################################
# TEDS (Tree Edit Distance-based Similarity) #
##############################################

def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

class _TreeNode:
    """Noeud simplifié pour le calcul TEDS."""

    __slots__ = ("tag", "text", "children")

    def __init__(self, tag: str, text: str = ""):
        self.tag = tag
        self.text = text
        self.children: list[_TreeNode] = []

    @property
    def size(self) -> int:
        return 1 + sum(c.size for c in self.children)
    
    def __repr__(self):
        return f"Node({self.tag}, '{self.text[:20]}', children={len(self.children)})"
    
def _html_to_tree(html_str: str) -> _TreeNode:
    """Parse un fragment HTML de tableau en arbre _TreeNode."""
    html_str = html_str.strip()
    if not html_str.lower().startswith("<table"):
        html_str = f"<table>{html_str}</table>"

    try:
        root = etree.fromstring(html_str, parser=etree.HTMLParser())
    except etree.XMLSyntaxError:
        print(f"[ERROR] : Broken HTML table")

    table_el = root.find(".//table")
    if table_el is None:
        return _TreeNode("table")
    
    def _build(el) -> _TreeNode:
        tag = etree.QName(el.tag).localname if isinstance(el.tag, str) else "unknown"
        text = _normalize_ws((el.text or "") + "".join(
            (child.tail or "") for child in el
        ))
        node = _TreeNode(tag, text)
        for child in el:
            child_tag = etree.QName(child.tag).localname if isinstance(child.tag, str) else None
            if child_tag in ("thead", "tbody", "tr", "th", "td", "table"):
                node.children.append(_build(child))
        return node
    
    return _build(table_el)

def _tree_edit_distance(t1: _TreeNode, t2: _TreeNode) -> int:
    """Distance d'édition d'arbre simplifiée (top-down récursif avec mémo)."""
    memo: dict[tuple[int, int], int] = {}

    def _dist(n1: _TreeNode | None, n2: _TreeNode | None) -> int:
        if n1 is None and n2 is None:
            return 0
        if n1 is None:
            return n2.size
        if n2 is None:
            return n1.size
        
        key = (id(n1), id(n2))
        if key in memo:
            return memo[key]
        
        sub_cost = 0 if (n1.tag == n2.tag and n1.text == n2.text) else 1

        c1, c2 = n1.children, n2.children
        len1, len2 = len(c1), len(c2)
        dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]

        for i in range(1, len1 + 1):
            dp[i][0] = dp[i-1][0] + c1[i-1].size
        for j in range(1, len2 + 1):
            dp[0][j] = dp[0][j-1] + c2[j-1].size

        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                dp[i][j] = min(
                    dp[i-1][j] + c1[i-1].size,
                    dp[i][j-1] + c2[j-1].size,
                    dp[i-1][j-1] + _dist(c1[i-1], c2[j-1])
                )

        result = sub_cost + dp[len1][len2]
        memo[key] = result
        return result
    
    return _dist(t1, t2)

def teds(pred_html: str, ref_html: str) -> float:
    """TEDS - Tree Edit Distance-based Similarity. Score entre 0 et 1 (1 = parfait)."""
    t_pred = _html_to_tree(pred_html)
    t_ref = _html_to_tree(ref_html)

    dist = _tree_edit_distance(t_pred, t_ref)
    max_size = max(t_pred.size, t_ref.size)

    if max_size == 0:
        return 1.0
    
    return max(0.0, 1.0 - dist / max_size)

############################################
# Convertisseur tableau Markdown vers HTML #
############################################

def markdown_table_to_html(md_table: str) -> str:
    """Convertit un tableau Markdown simple en HTML <table> avec <thead>/<tbody>."""
    lines = [l.strip() for l in md_table.strip().splitlines() if l.strip()]
    if not lines:
        return "<table></table>"

    header_rows: list[str] = []
    body_rows: list[str] = []
    past_separator = False

    for line in lines:
        if re.match(r"^\|[\s\-:|]+\|$", line):
            past_separator = True
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not past_separator:
            row_html = "".join(f"<th>{c}</th>" for c in cells)
            header_rows.append(f"<tr>{row_html}</tr>")
        else:
            row_html = "".join(f"<td>{c}</td>" for c in cells)
            body_rows.append(f"<tr>{row_html}</tr>")

    parts = []
    if header_rows:
        parts.append(f"<thead>{''.join(header_rows)}</thead>")
    if body_rows:
        parts.append(f"<tbody>{''.join(body_rows)}</tbody>")

    return f"<table>{''.join(parts)}</table>"

###############################################
# Précision / Rappel / F1-score pour le texte #
###############################################

def compute_prf(
    hits: int,
    substitutions: int,
    insertions: int,
    deletions: int,
) -> dict[str, float]:
    """Calcule Précision, Rappel et F1 à partir des compteurs d'alignement.

    - Précision = hits / (hits + substitutions + insertions)
      → parmi ce que l'outil produit, quelle proportion est correcte
    - Rappel = hits / (hits + substitutions + deletions)
      → parmi ce qui existe dans la référence, quelle proportion est retrouvée
    - F1 = 2·P·R / (P + R)

    Fonctionne aussi bien au niveau caractère qu'au niveau mot.
    """
    n_pred = hits + substitutions + insertions
    n_ref = hits + substitutions + deletions

    precision = hits / n_pred if n_pred > 0 else 0.0
    recall = hits / n_ref if n_ref > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}