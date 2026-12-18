"""Reports as LaTeX (the user prefers reading LaTeX to Markdown, Dec 16).

    python -m gdzero texreport FILE.md [-o FILE.tex]     convert one Markdown report to a LaTeX document

The report generators (curve, study, transfer) build their text as Markdown and write a .tex next to it
through md_to_tex. Supported Markdown: # headings, paragraphs, - / 1. lists (one nesting level), pipe
tables, **bold**, *italic*, `code`, [links](url), ``` code blocks, > quotes. Everything else is escaped.
Compile: pdflatex FILE.tex (twice for the table of contents is not needed: there is none).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{longtable}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{newunicodechar}
\newunicodechar{→}{\ensuremath{\rightarrow}}
\newunicodechar{←}{\ensuremath{\leftarrow}}
\newunicodechar{≥}{\ensuremath{\geq}}
\newunicodechar{≤}{\ensuremath{\leq}}
\newunicodechar{×}{\ensuremath{\times}}
\newunicodechar{±}{\ensuremath{\pm}}
\newunicodechar{≈}{\ensuremath{\approx}}
\newunicodechar{−}{\ensuremath{-}}
\newunicodechar{µ}{\ensuremath{\mu}}
\newunicodechar{…}{\ldots}
\newunicodechar{ᵀ}{\ensuremath{^{T}}}
\newunicodechar{√}{\ensuremath{\surd}}
\newunicodechar{✓}{\ensuremath{\checkmark}}
\usepackage{amssymb}
\setlist{noitemsep,topsep=3pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\renewcommand{\arraystretch}{1.15}
"""

_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
            "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}"}


def esc(s: str) -> str:
    return "".join(_SPECIAL.get(c, c) for c in s)


def inline(s: str) -> str:
    """Markdown inline -> LaTeX: code first (its content is literal), then links, bold, italic."""
    out, pos = [], 0
    for m in re.finditer(r"`([^`]+)`", s):
        out.append(_inline_text(s[pos:m.start()]))
        code = esc(m.group(1)).replace("-", "-{}")
        for ch in ("/", ".", r"\_", "-{}", ",", r"\textbar{}"):  # let long paths and flags break across lines
            code = code.replace(ch, ch + r"\allowbreak{}")
        out.append(r"\texttt{" + code + "}")
        pos = m.end()
    out.append(_inline_text(s[pos:]))
    return "".join(out)


def _inline_text(s: str) -> str:
    parts, pos = [], 0
    for m in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", s):
        parts.append(_emph(s[pos:m.start()]))
        parts.append(r"\href{" + m.group(2).replace("%", r"\%").replace("#", r"\#") + "}{" + _emph(m.group(1)) + "}")
        pos = m.end()
    parts.append(_emph(s[pos:]))
    return "".join(parts)


def _emph(s: str) -> str:
    s = esc(s)
    s = re.sub(r'"([^"\n]+?)"', r"``\1''", s)  # straight quotes -> TeX quotes
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
    return s


def _table(rows: list[str]) -> list[str]:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], [r for r in cells[2:]] if len(cells) > 1 and set(rows[1].replace("|", "").strip()) <= set("-: ") else cells[1:]
    n = len(head)
    wide = (sum(len(" ".join(r)) for r in cells) / max(1, len(cells)) > 90
            or max((len(c) for r in cells for c in r), default=0) > 45
            # summed column widths (chars at \\small, ~100 fit a line, plus padding per column)
            or sum(max((len(r[i]) for r in cells if i < len(r)), default=0) + 3 for i in range(len(cells[0]))) > 100)
    if wide:  # long cells: every column with long text wraps (X), short ones stay l
        longest = [max((len(r[i]) for r in cells if i < len(r)), default=0) for i in range(n)]
        spec = "".join("X" if m > 25 else "l" for m in longest)
        if "X" not in spec:
            i = longest.index(max(longest))
            spec = spec[:i] + "X" + spec[i + 1:]
        out = [r"\begin{center}\small", r"\begin{tabularx}{\linewidth}{" + spec + "}", r"\toprule"]
        end = [r"\bottomrule", r"\end{tabularx}", r"\end{center}"]
    else:
        spec = "l" + "r" * (n - 1) if all(_numeric(r[1:]) for r in body if len(r) > 1) else "l" * n
        out = [r"\begin{center}\small", r"\begin{longtable}{" + spec + "}", r"\toprule"]
        end = [r"\bottomrule", r"\end{longtable}", r"\end{center}"]
    out.append(" & ".join(r"\textbf{" + inline(c) + "}" for c in head) + r" \\")
    out.append(r"\midrule")
    for r in body:
        r = (r + [""] * n)[:n]
        out.append(" & ".join(inline(c) for c in r) + r" \\")
    return out + end


def _numeric(cells: list[str]) -> bool:
    return all(re.fullmatch(r"[-+~]?[\d.,/%\s]*(\.\.\.)?\w{0,3}", c.strip().strip("*")) for c in cells)


def md_to_body(md: str) -> str:
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    list_stack: list[str] = []

    def close_lists(level: int = 0) -> None:
        while len(list_stack) > level:
            out.append(r"\end{" + list_stack.pop() + "}")

    para: list[str] = []

    def flush() -> None:
        if para:
            out.append(inline(" ".join(para)))
            out.append("")
            para.clear()

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if s.startswith("```"):
            flush(); close_lists()
            j = i + 1
            block = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                block.append(lines[j]); j += 1
            out += [r"\begin{verbatim}"] + block + [r"\end{verbatim}"]
            i = j + 1
            continue
        if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            flush(); close_lists()
            j = i
            rows = []
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append(lines[j]); j += 1
            out += _table(rows)
            i = j
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            flush(); close_lists()
            level = len(m.group(1))
            cmd = {1: "section*", 2: "section", 3: "subsection", 4: "subsubsection"}.get(level, "paragraph")
            if level == 1:
                out.append(r"\section*{" + inline(m.group(2)) + "}")
            else:
                if re.match(r"^\d+(\.\d+)*\.?\s", m.group(2)):  # numbered by hand ("4.1 Moves"): keep it, no LaTeX number
                    cmd += "*"
                out.append("\\" + cmd + "{" + inline(m.group(2)) + "}")
            i += 1
            continue
        m = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", line)
        if m:
            flush()
            indent = len(m.group(1).expandtabs(4))
            level = 1 + (indent >= 2)
            kind = "enumerate" if m.group(2)[0].isdigit() else "itemize"
            if len(list_stack) < level:
                while len(list_stack) < level:
                    list_stack.append(kind); out.append(r"\begin{" + kind + "}")
            else:
                close_lists(level)
                if list_stack[-1] != kind:
                    close_lists(level - 1); list_stack.append(kind); out.append(r"\begin{" + kind + "}")
            text = [m.group(3)]
            j = i + 1
            while j < len(lines) and lines[j].strip() and not re.match(r"^\s*([-*+]|\d+[.)])\s+", lines[j]) \
                    and lines[j].startswith(" ") and not lines[j].strip().startswith("|"):
                text.append(lines[j].strip()); j += 1
            out.append(r"\item " + inline(" ".join(text)))
            i = j
            continue
        if s.startswith(">"):
            flush(); close_lists()
            q = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q.append(lines[i].strip()[1:].strip()); i += 1
            out += [r"\begin{quote}", inline(" ".join(q)), r"\end{quote}"]
            continue
        if not s:
            flush()
            if list_stack and not (i + 1 < len(lines) and re.match(r"^\s*([-*+]|\d+[.)])\s+", lines[i + 1])):
                close_lists()
            i += 1
            continue
        if list_stack and line.startswith(" "):  # continuation of an item after a blank line
            out[-1] += " " + inline(s)
            i += 1
            continue
        close_lists()
        para.append(s)
        i += 1
    flush(); close_lists()
    return "\n".join(out)


def md_to_tex(md: str, title: str | None = None, author: str = "GDZero", date: str | None = None) -> str:
    lines = md.strip().splitlines()
    if title is None and lines and lines[0].startswith("# "):
        title, lines = lines[0][2:].strip(), lines[1:]
    head = PREAMBLE + r"\title{" + inline(title or "GDZero report") + "}\n" + r"\author{" + esc(author) + "}\n" + \
        r"\date{" + (esc(date) if date else r"\today") + "}\n"
    return head + "\\begin{document}\n\\maketitle\n\n" + md_to_body("\n".join(lines)) + "\n\n\\end{document}\n"


def write_tex(md: str, path: Path, title: str | None = None, date: str | None = None) -> Path:
    """Write the LaTeX version of a Markdown report (atomic)."""
    tex = path.with_suffix(".tex")
    tmp = tex.with_name(tex.name + ".tmp")
    tmp.write_text(md_to_tex(md, title, date=date), encoding="utf-8")
    tmp.replace(tex)
    return tex


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="gdzero texreport")
    p.add_argument("file")
    p.add_argument("-o", "--out", default="")
    a = p.parse_args(argv)
    src = Path(a.file)
    out = Path(a.out) if a.out else src.with_suffix(".tex")
    out.write_text(md_to_tex(src.read_text(encoding="utf-8")), encoding="utf-8")
    print(out)
