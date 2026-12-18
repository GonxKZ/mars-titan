#!/usr/bin/env python3
"""Build structured, zero-XSS JSON data for the MARS-TITAN V15 Memoria I+D view.

Parses the unified research memory document in ``docs/research/`` into
``site/data/research_memories.json`` so the GitHub Pages observatory can render
rich editorial Markdown, CSP-safe SVG diagrams from Mermaid flowcharts,
chronological timeline milestones, and instant full-text search at 60 fps
using safe DOM construction (zero ``innerHTML``).

Inline run encoding (compact, zero-XSS, JSON-native):
- ``str`` -> plain text node
- ``["b", text]`` -> ``<strong>``
- ``["i", text]`` -> ``<em>``
- ``["c", text]`` -> ``<code>``
- ``["m", text]`` -> inline math ``<span class="math-inline">``
- ``["a", label, href]`` -> safe ``https://`` or ``http://`` ``<a>`` link

Idempotent and safe to re-run whenever ``docs/research/*.md`` are updated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "site" / "data" / "research_memories.json"

DOC_SPECS: tuple[dict[str, str], ...] = (
    {
        "id": "memoria_unificada",
        "short_label": "Memoria Unificada I+D",
        "title": (
            "Memoria Unificada e Hiperexhaustiva de Investigación — "
            "MARS-TITAN (Noviembre – Diciembre 2026)"
        ),
        "subtitle": (
            "Relato completo en español llano de toda la investigación: producción "
            "NVIDIA RTX PRO 6000 Blackwell sm_120 (1× 96 GiB y 2× 192 GiB con guarda "
            "<= 91 EUR), laboratorio local NVIDIA RTX 5050 sm_120, contingencia A4 "
            "(B200 sm_100), recibos históricos DGX Spark (GB10 sm_121), Olas 1–5, "
            "Fases 0–2A, consolidación V15 23443003 (56 módulos, 6.506 pruebas sin "
            "fallos, 6/6 CTest), Olas 3J–5E y cosecha completa en silicio Blackwell."
        ),
        "rel_path": "docs/research/memoria_investigacion_unificada_mars_titan.md",
        "repo_url": (
            "https://github.com/GonxKZ/mars-titan/blob/main/"
            "docs/research/memoria_investigacion_unificada_mars_titan.md"
        ),
    },
)

DATE_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2}|\d{1,2}(?:[–-]\d{1,2})?\s+de\s+[a-záéíóú]+\s+de\s+\d{4})",
    re.IGNORECASE,
)

WAVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Olas 3J–3N · Frontera",
        re.compile(r"\b(?:olas 3j|ola 3[j-n]|360°-jepa|oplora|23443003)\b", re.I),
    ),
    (
        "Olas 4D–5E · Arena y Escala",
        re.compile(r"\b(?:olas 4d|ola 4[d-f]|olas 5a|ola 5[a-e]|fsdp2|active-csr)\b", re.I),
    ),
    (
        "Olas 3B–3H · Blackwell",
        re.compile(r"\b(?:olas 3b|olas? 3[c-h]|bf59da91)\b", re.I),
    ),
    (
        "Olas 4–4C · RL C++20",
        re.compile(r"\b(?:olas 4–4c|olas 4-4c|ola 4c|4–4c)\b", re.I),
    ),
    (
        "JEPA V2 · F1..F5",
        re.compile(r"\bjepa v2\b", re.I),
    ),
    (
        "Fase 1 · ceddf98f",
        re.compile(r"\b(?:fase 1|ceddf98f|exp a|41/41|221/221|453,7)\b", re.I),
    ),
    (
        "Fase 0 · RTX 5050",
        re.compile(r"\b(?:fase 0|rtx 5050|2b3e3102|astra max|cuobjdump|p0\.0)\b", re.I),
    ),
    (
        "DGX Spark (GB10)",
        re.compile(r"\b(?:dgx spark|gb10|sm_121|117,0 gib|memoria unificada)\b", re.I),
    ),
    (
        "Ola 5 V15 (55 ép)",
        re.compile(r"\b(?:ola 5|55 épocas|3 extremidades|106,48|post-fix)\b", re.I),
    ),
    (
        "Ola 4 V15",
        re.compile(r"\b(?:ola 4|35 épocas|59 módulos|época 29|\.ftz)\b", re.I),
    ),
    (
        "Olas 1-3 V15",
        re.compile(r"\b(?:ola 1|olas 1|ola 3|35 innovaciones|bitemporales|c\+\+20)\b", re.I),
    ),
    (
        "Semanas 1-2",
        re.compile(r"\b(?:semanas 1|hipótesis|cementerio|22 nov|v13/v14)\b", re.I),
    ),
    (
        "Producción DS1/DS2",
        re.compile(r"\b(?:google cloud|rtx pro 6000|blackwell|autosizer|dinámico|gdrive2)\b", re.I),
    ),
    (
        "Transparencia",
        re.compile(r"\b(?:transparencia|pendiente|límites|glosario)\b", re.I),
    ),
)

INLINE_TOKEN_RE = re.compile(
    r"(`[^`\n]+`)"
    r"|(\[[^\]]+\]\((?:[^)\s]+)\))"
    r"|(\*\*(?:[^*\n]|(?<!\*)\*(?!\*))+?\*\*)"
    r"|(\*[^*\n]+?\*)"
    r"|(\$[^$\n]+?\$)"
)
GITHUB_BLOB_BASE = "https://github.com/GonxKZ/mars-titan/blob/main/"
NESTED_EM_RE = re.compile(r"\*([^*\n]+?)\*")


def slugify(text: str, fallback: str = "sec") -> str:
    """Create a deterministic URL-safe slug."""
    cleaned = text.lower()
    replacements = {
        "á": "a",
        "é": "e",
        "í": "i",
        "ó": "o",
        "ú": "u",
        "ü": "u",
        "ñ": "n",
    }
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    cleaned = re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")
    return (cleaned[:64].strip("-")) or fallback


def _resolve_relative_href(href: str) -> str | None:
    """Resolve safe repo-relative doc links to GitHub HTTPS URLs."""
    if href.startswith(("https://", "http://")):
        return href
    if href.startswith(("#", "mailto:", "javascript:", "data:")):
        return None
    clean = href.split("#", 1)[0]
    if not clean:
        return None
    rel = Path("docs/research") / clean
    parts: list[str] = []
    for part in rel.parts:
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
        else:
            parts.append(part)
    if not parts:
        return None
    return GITHUB_BLOB_BASE + "/".join(parts)


def parse_inline(text: str) -> list[str | list[str]]:
    """Parse inline Markdown into compact safe runs (no raw HTML)."""
    runs: list[str | list[str]] = []
    pos = 0
    for match in INLINE_TOKEN_RE.finditer(text):
        start, end = match.span()
        if start > pos:
            runs.append(text[pos:start])
        g_code, g_link, g_bold, g_em, g_math = match.groups()
        if g_code is not None:
            runs.append(["c", g_code[1:-1]])
        elif g_link is not None:
            inner = g_link[1:-1]
            sep = inner.rfind("](")
            if sep != -1:
                label = NESTED_EM_RE.sub(r"\1", inner[:sep]).replace("**", "").replace("`", "")
                href = _resolve_relative_href(inner[sep + 2 :])
                if href:
                    runs.append(["a", label, href])
                else:
                    runs.append(label)
            else:
                runs.append(g_link)
        elif g_bold is not None:
            cleaned_bold = NESTED_EM_RE.sub(r"\1", g_bold[2:-2]).replace("`", "")
            runs.append(["b", cleaned_bold])
        elif g_em is not None:
            runs.append(["i", g_em[1:-1].replace("`", "")])
        elif g_math is not None:
            runs.append(["m", g_math[1:-1]])
        pos = end
    if pos < len(text):
        runs.append(text[pos:])
    if not runs:
        runs.append(text)
    return runs


def runs_plain_text(runs: list[str | list[str]]) -> str:
    """Flatten compact inline runs back into plain text."""
    return "".join(r if isinstance(r, str) else r[1] for r in runs)


def strip_markdown_plain(text: str) -> str:
    """Strip common Markdown syntax to plain searchable text."""
    out = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    out = re.sub(r"[`*_~#>$]", " ", out)
    out = re.sub(r"\s+", " ", out)
    return out.strip()


def split_table_row(line: str) -> list[str]:
    """Split a Markdown pipe-table row cleanly while preserving code/math pipes."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    cells: list[str] = []
    buf: list[str] = []
    escaped = False
    in_code = False
    in_math = False
    for ch in stripped:
        if escaped:
            buf.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
            if in_math:
                buf.append(ch)
        elif ch == "`" and not in_math:
            in_code = not in_code
            buf.append(ch)
        elif ch == "$" and not in_code:
            in_math = not in_math
            buf.append(ch)
        elif ch == "|" and not in_code and not in_math:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).strip())
    return cells


def is_table_separator(line: str) -> bool:
    """Return True if line looks like a Markdown table alignment separator."""
    stripped = line.strip()
    if "|" not in stripped or "-" not in stripped:
        return False
    cells = split_table_row(stripped)
    return bool(cells) and all(
        bool(re.fullmatch(r":?-{2,}:?", c.replace(" ", ""))) for c in cells if c != ""
    )


_MERMAID_HEADER_RE = re.compile(r"^(?:flowchart|graph)\s+(LR|RL|TD|TB|BT)\s*$", re.I)
_MERMAID_SUBGRAPH_RE = re.compile(r'^subgraph\s+([A-Za-z0-9_]+)(?:\s*\["([^"]+)"\]|\s+(.+))?$')
_MERMAID_NODE_RE = re.compile(r'^([A-Za-z0-9_]+)\s*\["([^"]+)"\]$')
_MERMAID_EDGE_SPLIT_RE = re.compile(r'\s*(?:-\.\s*"([^"]*)"\s*\.->|-->\|([^|]*)\||-\.->|-->)\s*')


def _compile_mermaid_flowchart(text: str) -> dict[str, Any] | None:
    """Compile a Mermaid flowchart block into a deterministic, zero-XSS SVG AST."""
    raw_lines = [
        ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("%%")
    ]
    if not raw_lines:
        return None
    header = _MERMAID_HEADER_RE.match(raw_lines[0])
    if not header:
        return None
    direction = header.group(1).upper()
    if direction == "TB":
        direction = "TD"

    subgraphs: list[dict[str, Any]] = []
    sg_stack: list[dict[str, Any]] = []
    nodes_by_id: dict[str, dict[str, Any]] = {}
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def ensure_node(node_id: str, label: str | None = None) -> None:
        cur_sg = sg_stack[-1]["id"] if sg_stack else None
        if node_id not in nodes_by_id:
            clean_label = label if label is not None else node_id
            lines = [
                part.strip()
                for part in clean_label.replace("\\n", "\n").splitlines()
                if part.strip()
            ]
            node = {
                "id": node_id,
                "lines": lines or [node_id],
                "subgraph": cur_sg,
            }
            nodes_by_id[node_id] = node
            nodes.append(node)
        elif label is not None:
            lines = [
                part.strip() for part in label.replace("\\n", "\n").splitlines() if part.strip()
            ]
            nodes_by_id[node_id]["lines"] = lines or [node_id]
        if cur_sg and node_id not in sg_stack[-1]["node_ids"]:
            sg_stack[-1]["node_ids"].append(node_id)
            if nodes_by_id[node_id]["subgraph"] is None:
                nodes_by_id[node_id]["subgraph"] = cur_sg

    for raw in raw_lines[1:]:
        if raw == "end":
            if sg_stack:
                sg_stack.pop()
            continue
        sg_m = _MERMAID_SUBGRAPH_RE.match(raw)
        if sg_m:
            sg_id = sg_m.group(1)
            sg_label = (sg_m.group(2) or sg_m.group(3) or sg_id).strip().strip('"')
            sg_obj: dict[str, Any] = {"id": sg_id, "label": sg_label, "node_ids": []}
            subgraphs.append(sg_obj)
            sg_stack.append(sg_obj)
            continue
        node_m = _MERMAID_NODE_RE.match(raw)
        if node_m:
            ensure_node(node_m.group(1), node_m.group(2))
            continue
        if "-->" in raw or "-.->" in raw or ".->" in raw:
            tokens: list[tuple[str, str, bool]] = []
            pos = 0
            for m in _MERMAID_EDGE_SPLIT_RE.finditer(raw):
                left = raw[pos : m.start()].strip()
                label = (m.group(1) or m.group(2) or "").strip()
                dashed = "." in m.group(0)
                tokens.append((left, label, dashed))
                pos = m.end()
            tail = raw[pos:].strip()
            if tokens and tail:
                chain_nodes = [tok[0] for tok in tokens] + [tail]
                parsed_ids: list[str] = []
                for item in chain_nodes:
                    nm = _MERMAID_NODE_RE.match(item)
                    if nm:
                        ensure_node(nm.group(1), nm.group(2))
                        parsed_ids.append(nm.group(1))
                    elif re.fullmatch(r"[A-Za-z0-9_]+", item):
                        ensure_node(item)
                        parsed_ids.append(item)
                for idx, (_, label, dashed) in enumerate(tokens):
                    if idx + 1 < len(parsed_ids):
                        edges.append(
                            {
                                "from": parsed_ids[idx],
                                "to": parsed_ids[idx + 1],
                                "label": label,
                                "dashed": dashed,
                            }
                        )

    if not nodes:
        return None
    return {
        "t": "diagram",
        "kind": "flowchart",
        "direction": direction,
        "subgraphs": subgraphs,
        "nodes": nodes,
        "edges": edges,
        "text": text,
    }


def parse_blocks(lines: list[str]) -> list[dict[str, Any]]:
    """Parse Markdown lines into structured AST blocks for safe, fast DOM rendering."""
    blocks: list[dict[str, Any]] = []
    n = len(lines)
    i = 0

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if re.fullmatch(r"(?:---+|\*\*\*+|___+)", stripped):
            blocks.append({"t": "hr"})
            i += 1
            continue

        fence_match = re.match(r"^(`{3,}|~{3,})\s*([A-Za-z0-9_+.-]*)\s*$", stripped)
        if fence_match:
            fence_char = fence_match.group(1)[0]
            fence_len = len(fence_match.group(1))
            lang = fence_match.group(2).lower()
            code_lines: list[str] = []
            i += 1
            while i < n:
                close_s = lines[i].strip()
                if close_s.startswith(fence_char * fence_len) and set(close_s) == {fence_char}:
                    i += 1
                    break
                code_lines.append(lines[i])
                i += 1
            code_text = "\n".join(code_lines)
            if lang == "mermaid":
                compiled = _compile_mermaid_flowchart(code_text)
                if compiled is not None:
                    blocks.append(compiled)
                    continue
            blocks.append({"t": "code", "lang": lang or "text", "text": code_text})
            continue

        if stripped.startswith("$$"):
            math_lines: list[str] = []
            if stripped.endswith("$$") and len(stripped) > 4:
                blocks.append({"t": "formula", "text": stripped[2:-2].strip()})
                i += 1
                continue
            first = stripped[2:].strip()
            if first:
                math_lines.append(first)
            i += 1
            while i < n:
                cur = lines[i].strip()
                if cur.endswith("$$"):
                    tail = cur[:-2].strip()
                    if tail:
                        math_lines.append(tail)
                    i += 1
                    break
                math_lines.append(lines[i])
                i += 1
            blocks.append({"t": "formula", "text": "\n".join(math_lines).strip()})
            continue

        h_match = re.match(r"^(#{3,6})\s+(.+?)\s*$", stripped)
        if h_match:
            level = len(h_match.group(1))
            raw_title = h_match.group(2)
            blocks.append(
                {
                    "t": "h",
                    "lvl": level,
                    "id": slugify(strip_markdown_plain(raw_title), fallback=f"h-{i}"),
                    "r": parse_inline(raw_title),
                }
            )
            i += 1
            continue

        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_text = re.sub(r"^>\s?", "", lines[i].strip())
                quote_lines.append(q_text)
                i += 1
            joined = "\n".join(quote_lines).strip()
            paras = [p.strip() for p in re.split(r"\n\s*\n", joined) if p.strip()]
            blocks.append(
                {
                    "t": "quote",
                    "p": [parse_inline(" ".join(p.splitlines())) for p in paras],
                }
            )
            continue

        if "|" in stripped and i + 1 < n and is_table_separator(lines[i + 1]):
            headers = split_table_row(lines[i])
            aligns_raw = split_table_row(lines[i + 1])
            aligns = []
            for cell in aligns_raw:
                c = cell.replace(" ", "")
                if c.startswith(":") and c.endswith(":"):
                    aligns.append("c")
                elif c.endswith(":"):
                    aligns.append("r")
                else:
                    aligns.append("l")
            i += 2
            rows: list[list[list[str | list[str]]]] = []
            while i < n:
                row_s = lines[i].strip()
                if not row_s or "|" not in row_s or row_s.startswith("#"):
                    break
                raw_cells = split_table_row(row_s)
                if len(raw_cells) < len(headers):
                    raw_cells.extend([""] * (len(headers) - len(raw_cells)))
                elif len(raw_cells) > len(headers):
                    raw_cells = raw_cells[: len(headers)]
                rows.append([parse_inline(c) for c in raw_cells])
                i += 1
            blocks.append(
                {
                    "t": "table",
                    "h": [parse_inline(h) for h in headers],
                    "a": aligns[: len(headers)],
                    "rows": rows,
                }
            )
            continue

        ul_match = re.match(r"^\s*[-*+]\s+(.+)$", line)
        ol_match = re.match(r"^\s*\d+\.\s+(.+)$", line)
        if ul_match or ol_match:
            ordered = bool(ol_match)
            item_pat = (
                re.compile(r"^\s*\d+\.\s+(.+)$") if ordered else re.compile(r"^\s*[-*+]\s+(.+)$")
            )
            items: list[list[str | list[str]]] = []
            while i < n:
                cur_line = lines[i]
                m = item_pat.match(cur_line)
                if m:
                    buf = [m.group(1).strip()]
                    i += 1
                    while i < n:
                        nxt = lines[i]
                        nxt_s = nxt.strip()
                        if not nxt_s:
                            break
                        if item_pat.match(nxt) or re.match(r"^\s*(?:[-*+]|\d+\.)\s+", nxt):
                            break
                        if nxt_s.startswith(("#", ">", "```", "~~~", "|")):
                            break
                        if nxt.startswith(("  ", "\t")):
                            buf.append(nxt_s)
                            i += 1
                        else:
                            break
                    items.append(parse_inline(" ".join(buf)))
                else:
                    break
            blocks.append({"t": "ol" if ordered else "ul", "items": items})
            continue

        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if not nxt_s:
                break
            if (
                nxt_s.startswith(("#", ">", "```", "~~~", "$$"))
                or re.fullmatch(r"(?:---+|\*\*\*+|___+)", nxt_s)
                or re.match(r"^\s*(?:[-*+]|\d+\.)\s+", nxt)
                or ("|" in nxt_s and i + 1 < n and is_table_separator(lines[i + 1]))
            ):
                break
            para_lines.append(nxt_s)
            i += 1
        blocks.append({"t": "p", "r": parse_inline(" ".join(para_lines))})

    return blocks


def detect_tags(doc_id: str, title: str, plain_excerpt: str) -> list[str]:
    """Assign concise semantic tags for filtering and milestone threading."""
    haystack = f"{title} {plain_excerpt[:500]}"
    tags: list[str] = []
    if doc_id == "dossier_wave4":
        tags.append("Wave-4 V15")
    for label, pattern in WAVE_PATTERNS:
        if pattern.search(haystack) and label not in tags:
            tags.append(label)
            if len(tags) >= 3:
                break
    if not tags:
        tags.append("V15 Beyond-SOTA" if doc_id == "memoria_2" else "Investigación")
    return tags


def extract_date_label(title: str, plain_excerpt: str) -> str:
    """Extract an honest date string from a heading or opening lines if present."""
    for text in (title, plain_excerpt[:240]):
        match = DATE_RE.search(text)
        if match:
            return match.group(1)
    return ""


def parse_document(spec: dict[str, str], repo_root: Path) -> dict[str, Any]:
    """Parse one Markdown research document into structured sections and blocks."""
    source_path = repo_root / spec["rel_path"]
    source_status = "repo_doc"
    resolved_path = source_path

    if not source_path.exists():
        return {
            "id": spec["id"],
            "short_label": spec["short_label"],
            "title": spec["title"],
            "doc_heading": spec["title"],
            "subtitle": spec["subtitle"],
            "rel_path": spec["rel_path"],
            "repo_url": spec["repo_url"],
            "source_status": "pending",
            "sha256": None,
            "line_count": 0,
            "word_count": 0,
            "section_count": 0,
            "intro_blocks": [
                {
                    "t": "p",
                    "r": [
                        "Documento pendiente de sincronización en el repositorio. "
                        "Ejecuta scripts/build_research_memories_site_data.py "
                        "cuando esté disponible."
                    ],
                }
            ],
            "sections": [],
        }

    raw_bytes = resolved_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw_text = raw_bytes.decode("utf-8")
    lines = raw_text.splitlines()

    doc_title = spec["title"]
    intro_lines: list[str] = []
    raw_sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    in_fence = False
    fence_marker = ""

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        fence_m = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_m:
            marker = fence_m.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif stripped.startswith(fence_marker * 3) and set(stripped) == {fence_marker}:
                in_fence = False
                fence_marker = ""

        if (
            not in_fence
            and idx <= 5
            and stripped.startswith("# ")
            and not stripped.startswith("## ")
        ):
            doc_title = strip_markdown_plain(stripped[2:].strip()) or doc_title
            continue

        if not in_fence and stripped.startswith("## ") and not stripped.startswith("### "):
            if current is not None:
                current["line_end"] = idx - 1
                raw_sections.append(current)
            heading_raw = stripped[3:].strip()
            current = {
                "heading_raw": heading_raw,
                "line_start": idx,
                "line_end": len(lines),
                "lines": [],
            }
            continue

        if current is None:
            intro_lines.append(line)
        else:
            current["lines"].append(line)

    if current is not None:
        current["line_end"] = len(lines)
        raw_sections.append(current)

    used_slugs: set[str] = set()
    sections: list[dict[str, Any]] = []
    for sec_idx, sec in enumerate(raw_sections, start=1):
        title_plain = strip_markdown_plain(sec["heading_raw"])
        base_slug = slugify(title_plain, fallback=f"sec-{sec_idx}")
        sec_id = base_slug
        suffix = 2
        while sec_id in used_slugs:
            sec_id = f"{base_slug}-{suffix}"
            suffix += 1
        used_slugs.add(sec_id)

        blocks = parse_blocks(sec["lines"])
        plain_body = strip_markdown_plain("\n".join(sec["lines"]))
        summary = plain_body[:220].rstrip()
        if len(plain_body) > 220:
            summary = summary.rsplit(" ", 1)[0] + "…"
        subheadings = [
            {"id": b["id"], "text": runs_plain_text(b["r"])}
            for b in blocks
            if b["t"] == "h" and b["lvl"] == 3
        ]
        tags = detect_tags(spec["id"], title_plain, plain_body)
        date_label = extract_date_label(title_plain, plain_body)
        table_count = sum(1 for b in blocks if b["t"] == "table")
        code_count = sum(1 for b in blocks if b["t"] in ("code", "diagram"))
        diagram_count = sum(1 for b in blocks if b["t"] == "diagram")

        sections.append(
            {
                "id": sec_id,
                "index": sec_idx,
                "title": title_plain,
                "title_runs": parse_inline(sec["heading_raw"]),
                "date": date_label,
                "tags": tags,
                "line_start": sec["line_start"],
                "line_end": sec["line_end"],
                "word_count": len(plain_body.split()),
                "table_count": table_count,
                "code_count": code_count,
                "diagram_count": diagram_count,
                "summary": summary,
                "subheadings": subheadings[:16],
                "blocks": blocks,
            }
        )

    intro_blocks = parse_blocks(intro_lines)
    total_words = len(strip_markdown_plain(raw_text).split())

    return {
        "id": spec["id"],
        "short_label": spec["short_label"],
        "title": spec["title"],
        "doc_heading": doc_title,
        "subtitle": spec["subtitle"],
        "rel_path": spec["rel_path"],
        "repo_url": spec["repo_url"],
        "source_status": source_status,
        "sha256": sha256,
        "line_count": len(lines),
        "word_count": total_words,
        "section_count": len(sections),
        "intro_blocks": intro_blocks,
        "sections": sections,
    }


def _find_section(
    docs_by_id: dict[str, dict[str, Any]], doc_id: str, pattern: str
) -> tuple[str, str]:
    """Locate the first section matching a regex pattern, falling back safely."""
    doc = docs_by_id.get(doc_id)
    if not doc or not doc["sections"]:
        for fallback_doc in docs_by_id.values():
            if fallback_doc["sections"]:
                return fallback_doc["id"], fallback_doc["sections"][0]["id"]
        return doc_id, ""
    rx = re.compile(pattern, re.IGNORECASE)
    for sec in doc["sections"]:
        if rx.search(sec["title"]):
            return doc_id, sec["id"]
    for sec in doc["sections"]:
        if rx.search(sec["summary"]):
            return doc_id, sec["id"]
    return doc_id, doc["sections"][0]["id"]


def build_milestones(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build magnetic timeline scrubber detents across the unified research memory."""
    docs_by_id = {d["id"]: d for d in docs}
    specs = (
        (
            "glosario",
            "Glosario",
            "Guía",
            "Traducción en español llano de cada concepto técnico y matemático",
            "memoria_unificada",
            r"Glosario rápido",
        ),
        (
            "dgx-spark",
            "DGX Spark",
            "Portada",
            "Todos los hitos verificados en directo sobre nuestra NVIDIA GB10 (<= 117 GiB)",
            "memoria_unificada",
            r"Capítulo 1",
        ),
        (
            "semanas-1-2",
            "Hipótesis H1-H5",
            "2026-11-22",
            "Cinco hipótesis falsables, primeras campañas DGX y cementerio de descartes",
            "memoria_unificada",
            r"Capítulo 2",
        ),
        (
            "nacimiento-v15",
            "Nace V15",
            "2026-12-02",
            "Investigación profunda internacional 2024-2026 y diseño sin cajas negras",
            "memoria_unificada",
            r"Capítulo 3",
        ),
        (
            "v15-olas-1-3",
            "Olas 1-3",
            "2026-12-06",
            "Purificación bitemporal DS1/DS2, 35 innovaciones matemáticas y motor C++20",
            "memoria_unificada",
            r"Capítulo 4",
        ),
        (
            "v15-ola-4",
            "Ola 4 · 35 ép",
            "2026-12-08",
            "Poda de 59 módulos muertos, tope 117 GiB, .ftz=0 y pruebas 35 ép / 1B / 4B",
            "memoria_unificada",
            r"Capítulo 5",
        ),
        (
            "v15-ola-5",
            "Ola 5 · 55 ép",
            "2026-12-09",
            "55 épocas en F1..F5, núcleo Triton 35-42x, diagnóstico de pérdida y RL 16/16",
            "memoria_unificada",
            r"Capítulo 6",
        ),
        (
            "produccion-ds1-ds2",
            "DS1/DS2 Blackwell",
            "2026-12-10",
            "Dimensionado dinámico DS1/DS2 para Google Cloud RTX PRO 6000, RTX 5050 y A4 B200",
            "memoria_unificada",
            r"Capítulo 7",
        ),
        (
            "transparencia",
            "Transparencia",
            "2026-12-10",
            "Qué queda pendiente, periodo 2024+ 100 % sellado y límites conocidos",
            "memoria_unificada",
            r"Capítulo 8",
        ),
        (
            "fase-0-rtx5050",
            "Fase 0 · RTX 5050",
            "2026-12-13",
            "Auditoría 2b3e3102, línea base GPU/PTX/SASS RTX 5050 y dictamen GPT-6.3 Astra Max",
            "memoria_unificada",
            r"Capítulo 9",
        ),
        (
            "fase-1-ceddf98f",
            "Fase 1 + Ola 2",
            "2026-12-13",
            (
                "Ola 2 (1d7483dc): 155/155 GPU, 0-sync F1–F5, 8/8 C1–C8 "
                "y Exp B2 DFL +22,65 % C++20 0-femto"
            ),
            "memoria_unificada",
            r"Capítulo 10",
        ),
        (
            "fase-2a-run1-f1-f3",
            "Fase 2A · Astra #3",
            "2026-12-13",
            (
                "Run 1 (F1+F3, PBO 0,2266) y Astra #3: Fase 1 CLEAR (8/8 C1–C8), "
                "4 reparaciones del evaluador y Run 2 restringido EN CURSO"
            ),
            "memoria_unificada",
            r"Capítulo 11",
        ),
        (
            "olas-3b-4c-blackwell",
            "Olas 3B–4C · G4",
            "2026-12-16",
            (
                "Consolidación bf59da91 (42 módulos, 6/6 CTest), ocho campañas 5/5 en "
                "RTX PRO 6000, RL C++20 0-femto real-OOS y agenda JEPA V2"
            ),
            "memoria_unificada",
            r"Capítulo 12",
        ),
        (
            "olas-3j-5e-frontera",
            "Olas 3J–5E · 23443003",
            "2026-12-16",
            (
                "Consolidación #5 (23443003, 56 módulos, 6.506/0 fallos), Olas 3J–3N, "
                "RL 4D–4F R3, purificador .v15b 5E, escala 7B <= 91 EUR y 20/20 Wave 3J"
            ),
            "memoria_unificada",
            r"Capítulo 13",
        ),
        (
            "v15-ola-6-113",
            "Ola 6 · 113/113",
            "2026-12-17",
            (
                "Ola 6 (19/19), DS1/DS2 P=114 (91,89M filas, 0 defectos) "
                "y 113/113 (9/9 ejes) en RTX PRO 6000 sm_120"
            ),
            "memoria_unificada",
            r"Capítulo 14",
        ),
        (
            "v15-prod-blackwell-cap15",
            "Prod Blackwell · Cap 15",
            "2026-12-17",
            (
                "Integracion JEPA+Tronco, parada por meseta 3-fases (100 ep) "
                "y cosecha real 2x RTX PRO 6000 (0 ECC verificados) + "
                "RTX 5050 (ECC N/A; 7.464 muestras)"
            ),
            "memoria_unificada",
            r"Capítulo 15",
        ),
        (
            "v15-w10-obs4-cap16",
            "W10.5 + Obs 4N/30D · Cap 16",
            "2026-12-18",
            (
                "Cierre P0-P3 W10/W10.5, F3 0-5D (<4 GiB, 0 host-syncs), "
                "Observabilidad 4 Niveles / 30 Dominios en lazo cerrado "
                "y 5/5 familias F1..F5 verificadas (54/54, 0 skips)"
            ),
            "memoria_unificada",
            r"Capítulo 16",
        ),
    )
    milestones: list[dict[str, Any]] = []
    for idx, (m_id, label, date, note, doc_id, pattern) in enumerate(specs):
        target_doc, target_sec = _find_section(docs_by_id, doc_id, pattern)
        milestones.append(
            {
                "id": m_id,
                "index": idx,
                "label": label,
                "date": date,
                "note": note,
                "doc_id": target_doc,
                "section_id": target_sec,
            }
        )
    return milestones


def build_payload(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Build the complete JSON payload for site/data/research_memories.json."""
    docs = [parse_document(spec, repo_root) for spec in DOC_SPECS]
    milestones = build_milestones(docs)
    all_tags = sorted({tag for doc in docs for sec in doc["sections"] for tag in sec["tags"]})
    return {
        "schema_version": 1,
        "project": "MARS-TITAN V15",
        "generator": "scripts/build_research_memories_site_data.py",
        "summary": {
            "documents_count": len(docs),
            "total_lines": sum(d["line_count"] for d in docs),
            "total_words": sum(d["word_count"] for d in docs),
            "total_sections": sum(d["section_count"] for d in docs),
            "tags": all_tags,
        },
        "milestones": milestones,
        "documents": docs,
    }


def build_publish_manifest(site_dir: Path) -> dict[str, Any]:
    """Build deterministic SHA-256 publish manifest for authorized public files in site/."""
    files: list[dict[str, Any]] = []
    candidates: list[Path] = []
    for pattern in ("*.html", "*.css", "*.js", "*.mjs"):
        candidates.extend(sorted(site_dir.glob(pattern)))
    for subdir in ("vendor", "fonts"):
        sub = site_dir / subdir
        if sub.is_dir():
            candidates.extend(sorted(p for p in sub.rglob("*") if p.is_file()))
    for data_name in ("observatory.json", "research_memories.json"):
        data_file = site_dir / "data" / data_name
        if data_file.is_file():
            candidates.append(data_file)

    seen: set[str] = set()
    for path in sorted(candidates, key=lambda p: p.relative_to(site_dir).as_posix()):
        rel = path.relative_to(site_dir).as_posix()
        if rel in seen:
            continue
        seen.add(rel)
        raw = path.read_bytes()
        files.append(
            {
                "path": rel,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    return {
        "schema_version": 1,
        "project": "MARS-TITAN V15",
        "generator": "scripts/build_research_memories_site_data.py",
        "files_count": len(files),
        "files": files,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build site/data/research_memories.json from docs/research/*.md."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON path.",
    )
    args = parser.parse_args(argv)

    payload = build_payload(args.repo_root.resolve())
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    output_path.write_text(serialized, encoding="utf-8")

    summary = payload["summary"]
    print(
        f"Wrote {output_path} ({len(serialized.encode('utf-8')):,} bytes): "
        f"{summary['documents_count']} docs, {summary['total_sections']} sections, "
        f"{summary['total_lines']:,} lines, {summary['total_words']:,} words"
    )
    for doc in payload["documents"]:
        print(
            f"  - {doc['id']}: status={doc['source_status']} "
            f"sections={doc['section_count']} lines={doc['line_count']} "
            f"sha={str(doc['sha256'] or 'none')[:12]}"
        )
    if output_path == DEFAULT_OUTPUT.resolve():
        manifest = build_publish_manifest(output_path.parent.parent)
        manifest_path = output_path.parent / "publish_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Wrote {manifest_path} ({manifest['files_count']} authorized public files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
