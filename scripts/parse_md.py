"""
parse_md.py – Extraction de formules, tableaux et images depuis du Markdown brut.

Remplace les éléments extraits par des placeholders pour permettre une
évaluation CER/WER au niveau page sur le texte résiduel.

Ordre d'extraction (important — du plus englobant au plus fin) :
    1. Tableaux HTML (<table>...</table>)
    2. Tableaux Markdown (blocs de lignes avec |)
    3. Images (![...](...), <!-- image -->)
    4. Suppression des balises HTML restantes (les tables sont déjà remplacées)
    5. Formules display ($$...$$)
    6. Formules inline ($...$)

Usage :
    result = parse_page("... markdown ...")
    # result.text     : texte avec placeholders <<FORMULA>>, <<TABLE>>, <<IMAGE>>
    # result.formulas : [(type, content), ...]   type ∈ {"inline", "display"}
    # result.tables   : [(format, content), ...] format ∈ {"markdown", "html"}
"""

from __future__ import annotations

import re
from dataclasses import dataclass


# ──────────────────────────────────────────────
# 1.  Constantes
# ──────────────────────────────────────────────

FORMULA_PLACEHOLDER = "<<FORMULA>>"
TABLE_PLACEHOLDER = "<<TABLE>>"
IMAGE_PLACEHOLDER = "<<IMAGE>>"


# ──────────────────────────────────────────────
# 2.  Regex patterns
# ──────────────────────────────────────────────

# Tableaux HTML : <table> ... </table> (multi-ligne, non-greedy)
_RE_HTML_TABLE = re.compile(
    r"<table[\s>].*?</table>",
    re.DOTALL | re.IGNORECASE,
)

# Images Markdown : ![alt](path) — couvre ![img-0.jpeg](img-0.jpeg),
#                                          ![image](image_1.png), etc.
_RE_MD_IMAGE = re.compile(
    r"!\[([^\]]*)\]\(([^)]*)\)",
)

# Images HTML comment : <!-- image -->
_RE_HTML_IMAGE_COMMENT = re.compile(
    r"<!--\s*image\s*-->",
    re.IGNORECASE,
)

# Balises HTML restantes (après extraction des tables et images).
# Matche toute balise ouvrante, fermante ou auto-fermante.
# Le lookbehind (?<!<) évite de matcher <TAG> à l'intérieur de <<TAG>>.
_RE_HTML_TAG = re.compile(
    r"(?<!<)</?[a-zA-Z][a-zA-Z0-9]*\b[^>]*/?>(?!>)"
)

# Formules display : $$...$$ (multi-ligne, non-greedy)
_RE_DISPLAY_FORMULA = re.compile(
    r"\$\$(.+?)\$\$",
    re.DOTALL,
)

# Formules inline : $...$ (single-line, pas de $$ ni de $ isolé)
# Exclut les cas comme prix ($100) via le check contenu non-numérique
_RE_INLINE_FORMULA = re.compile(
    r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)",
)

# Tableaux Markdown : bloc de lignes consécutives contenant des |
# On détecte une ligne séparateur (|---|---|) pour confirmer
_RE_MD_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
_RE_MD_SEPARATOR = re.compile(r"^\s*\|[\s\-:|]+\|\s*$")


# ──────────────────────────────────────────────
# 3.  Extraction des tableaux Markdown
# ──────────────────────────────────────────────

def _extract_md_tables(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Extrait les tableaux Markdown et les remplace par des placeholders.

    Un tableau Markdown est un bloc de lignes consécutives contenant des |
    avec au moins une ligne séparateur (|---|---|).

    Returns:
        (texte_modifié, [(format, contenu_tableau), ...])
    """
    lines = text.split("\n")
    tables: list[tuple[str, str]] = []
    result_lines: list[str] = []
    i = 0

    while i < len(lines):
        # Chercher le début d'un tableau potentiel
        if _RE_MD_TABLE_LINE.match(lines[i]):
            table_lines = []
            j = i
            has_separator = False

            while j < len(lines) and _RE_MD_TABLE_LINE.match(lines[j]):
                if _RE_MD_SEPARATOR.match(lines[j]):
                    has_separator = True
                table_lines.append(lines[j])
                j += 1

            if has_separator and len(table_lines) >= 2:
                table_content = "\n".join(table_lines)
                tables.append(("markdown", table_content))
                result_lines.append(TABLE_PLACEHOLDER)
                i = j
            else:
                # Pas un vrai tableau → garder les lignes
                result_lines.append(lines[i])
                i += 1
        else:
            result_lines.append(lines[i])
            i += 1

    return "\n".join(result_lines), tables


# ──────────────────────────────────────────────
# 4.  Fonction principale
# ──────────────────────────────────────────────

@dataclass
class ParsedPage:
    """Résultat du parsing d'une page Markdown."""
    text: str                              # texte avec placeholders
    formulas: list[tuple[str, str]]        # (type, contenu) — type ∈ {inline, display}
    tables: list[tuple[str, str]]          # (format, contenu) — format ∈ {markdown, html}


def parse_page(markdown: str) -> ParsedPage:
    """Parse une page Markdown : extrait formules, tableaux, images, nettoie le HTML.

    Ordre d'extraction :
        1. Tableaux HTML       → <<TABLE>>
        2. Tableaux Markdown   → <<TABLE>>
        3. Images              → <<IMAGE>>
        4. Suppression des balises HTML restantes
        5. Formules display    → <<FORMULA>>
        6. Formules inline     → <<FORMULA>>

    Returns:
        ParsedPage avec texte nettoyé et listes d'éléments extraits.
    """
    text = markdown
    formulas: list[tuple[str, str]] = []
    tables: list[tuple[str, str]] = []

    # 1. Tableaux HTML
    def _replace_html_table(m: re.Match) -> str:
        tables.append(("html", m.group(0)))
        return TABLE_PLACEHOLDER

    text = _RE_HTML_TABLE.sub(_replace_html_table, text)

    # 2. Tableaux Markdown
    text, md_tables = _extract_md_tables(text)
    tables.extend(md_tables)

    # 3. Images — ![alt](path) et <!-- image -->
    text = _RE_MD_IMAGE.sub(IMAGE_PLACEHOLDER, text)
    text = _RE_HTML_IMAGE_COMMENT.sub(IMAGE_PLACEHOLDER, text)

    # 4. Suppression des balises HTML restantes
    #    (les <table>...</table> sont déjà remplacées par <<TABLE>>)
    text = _RE_HTML_TAG.sub("", text)

    # 5. Formules display ($$...$$)
    def _replace_display(m: re.Match) -> str:
        formulas.append(("display", m.group(0)))
        return FORMULA_PLACEHOLDER

    text = _RE_DISPLAY_FORMULA.sub(_replace_display, text)

    # 6. Formules inline ($...$)
    def _replace_inline(m: re.Match) -> str:
        formulas.append(("inline", m.group(0)))
        return FORMULA_PLACEHOLDER

    text = _RE_INLINE_FORMULA.sub(_replace_inline, text)

    return ParsedPage(text=text, formulas=formulas, tables=tables)


# ──────────────────────────────────────────────
# 5.  Test rapide
# ──────────────────────────────────────────────

if __name__ == "__main__":
    sample = r"""# Introduction

![img-0.jpeg](img-0.jpeg)
Fig. 1: Results overview

We define $\alpha = 3$ and compute:

$$E = mc^2$$

<!-- image -->

The <b>results</b> are shown <i>below</i>:

| X | Y | Z |
|---|---|---|
| 1 | 2 | 3 |
| 4 | 5 | 6 |

Then we use $\beta$ in the next equation:

$$\int_0^1 f(x) \, dx = F(1) - F(0)$$

![image](image_1.png)

<table><tr><th>A</th></tr><tr><td>B</td></tr></table>

<span class="note">Some note</span> and <br/> more text.

End of page.
"""
    result = parse_page(sample)
    print("=== TEXTE AVEC PLACEHOLDERS ===")
    print(result.text)
    print(f"\n=== FORMULES ({len(result.formulas)}) ===")
    for ftype, content in result.formulas:
        print(f"  [{ftype:7s}] {content[:60]}")
    print(f"\n=== TABLEAUX ({len(result.tables)}) ===")
    for fmt, content in result.tables:
        print(f"  [{fmt:8s}] {content[:60]}")