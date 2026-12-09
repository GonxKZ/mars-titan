#!/usr/bin/env python3
"""Build structured, zero-XSS JSON data for the MARS-TITAN V15 Memorias I+D view.

Parses the four canonical living research documents in ``docs/research/`` into
``site/data/research_memories.json`` so the GitHub Pages observatory can render
rich editorial Markdown, chronological timeline milestones, and instant full-text
search at 60 fps using safe DOM construction (zero ``innerHTML``).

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
WAVE4_AUDIT_FALLBACK = Path("/home/gpic/.cache/v15_audit/w4_exp35_postfix_gpu_verification.md")

DOC_SPECS: tuple[dict[str, str], ...] = (
    {
        "id": "dia_a_dia",
        "short_label": "Día a Día",
        "title": "Memoria Día a Día (Cuaderno Vivo de Investigación)",
        "subtitle": (
            "Registro cronológico diario: hipótesis, mediciones, placebos y "
            "cierres de campañas Waves 1 a V15 Wave-4."
        ),
        "rel_path": "docs/research/living-research-log.md",
        "repo_url": (
            "https://github.com/GonxKZ/mars-titan/blob/main/docs/research/living-research-log.md"
        ),
    },
    {
        "id": "memoria_1",
        "short_label": "Memoria 1",
        "title": "Memoria de Investigación 1 (Evolución Waves 1 -> V15 Wave-4)",
        "subtitle": (
            "Libro mayor permanente de experimentos, cementerio de ideas "
            "rechazadas y evolución hacia V15."
        ),
        "rel_path": "docs/research/mmarrs_experiment_memory.md",
        "repo_url": (
            "https://github.com/GonxKZ/mars-titan/blob/main/"
            "docs/research/mmarrs_experiment_memory.md"
        ),
    },
    {
        "id": "memoria_2",
        "short_label": "Memoria 2 (V15)",
        "title": "Memoria de Investigación 2 (MARS-TITAN V15 Beyond-SOTA)",
        "subtitle": (
            "Plan maestro §§1-21+: arquitectura Beyond-SOTA, auditoría "
            "dual-Blackwell y cierre empírico V15."
        ),
        "rel_path": "docs/research/memoria_investigacion_2_v15_beyond_sota.md",
        "repo_url": (
            "https://github.com/GonxKZ/mars-titan/blob/main/"
            "docs/research/memoria_investigacion_2_v15_beyond_sota.md"
        ),
    },
    {
        "id": "dossier_wave4",
        "short_label": "Dossier Wave-4",
        "title": "Dossier Wave-4 y Pruebas en Vivo 35 ép / 1B / 4B",
        "subtitle": (
            "Innovaciones bare-metal Wave-4, caza de bugs, trazado cero-sync "
            "y recibos #3240 en IEEE FP32 puro."
        ),
        "rel_path": (
            "docs/research/v15_wave4_baremetal_geometry_bughunt_and_tracing_dossier_es.md"
        ),
        "repo_url": (
            "https://github.com/GonxKZ/mars-titan/blob/main/docs/research/"
            "v15_wave4_baremetal_geometry_bughunt_and_tracing_dossier_es.md"
        ),
    },
)

DATE_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2}|\d{1,2}(?:[–-]\d{1,2})?\s+de\s+[a-záéíóú]+\s+de\s+\d{4})",
    re.IGNORECASE,
)

WAVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Wave-4 V15",
        re.compile(
            r"\b(?:wave[- ]?4|w4|pillar [a-d]|#3240|#3235|35[- ]?ep|4\.0b|bema)\b",
            re.I,
        ),
    ),
    (
        "Wave-3 V15",
        re.compile(
            r"\b(?:wave[- ]?3|w3|km[- ]?fpr|hsr[- ]?norm|conicglu|35 innovaciones)\b",
            re.I,
        ),
    ),
    (
        "Wave-2 V15",
        re.compile(r"\b(?:wave[- ]?2|w2|bitemporal|fm[- ]?8|denoising)\b", re.I),
    ),
    (
        "Wave-1 V15",
        re.compile(r"\b(?:v15|beyond[- ]?sota|tradingview|gtavi|gta vi|ssa)\b", re.I),
    ),
    (
        "V14 / 10h DGX",
        re.compile(r"\b(?:v13|v14|10\.17h|10h|§22\.1[1-3]|astra)\b", re.I),
    ),
    (
        "Wave-11",
        re.compile(r"\b(?:wave[- ]?11|ola 11|omni_5fam|503\.7m|1,007m)\b", re.I),
    ),
    (
        "Wave-10",
        re.compile(r"\b(?:wave[- ]?10|ola 10|master v10|1926[–-]2023)\b", re.I),
    ),
    ("Wave-9", re.compile(r"\b(?:wave[- ]?9|ola 9|master v9)\b", re.I)),
    (
        "Wave-8",
        re.compile(r"\b(?:wave[- ]?8|ola 8|cgwm|gauge de riemann)\b", re.I),
    ),
    ("Wave-7", re.compile(r"\b(?:wave[- ]?7|ola 7|ml4t|dsr/pbo)\b", re.I)),
    (
        "Waves 5-6",
        re.compile(
            r"\b(?:waves?\s*5|wave[- ]?6|ola 5|ola 6|f5_apex|"
            r"negative[- ]?aware|arsenal[- ]?32)\b",
            re.I,
        ),
    ),
    (
        "Waves 1-4",
        re.compile(
            r"\b(?:ola 4|wave[- ]?[1-4]|h1\.|hipótesis|reglas del cuaderno|"
            r"estado medido|graveyard|leaderboard)\b",
            re.I,
        ),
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
            blocks.append({"t": "code", "lang": lang or "text", "text": "\n".join(code_lines)})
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
        if spec["id"] == "dossier_wave4" and WAVE4_AUDIT_FALLBACK.exists():
            resolved_path = WAVE4_AUDIT_FALLBACK
            source_status = "audit_fallback"
        else:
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
        code_count = sum(1 for b in blocks if b["t"] == "code")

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
    """Build magnetic timeline scrubber detents across Waves 1..11, V14, and V15."""
    docs_by_id = {d["id"]: d for d in docs}
    specs = (
        (
            "wave-1-4",
            "Waves 1-4",
            "2026-11-22",
            "Titans-MAC xrank, memoria madura y 4 familias",
            "dia_a_dia",
            r"Estado medido|Hipótesis abiertas",
        ),
        (
            "wave-5-6",
            "Waves 5-6",
            "2026-11-25",
            "Multimodalidad 144/144, Familia F5 y NegativeAware",
            "dia_a_dia",
            r"Capítulo 15|Waves 5|Ola 5",
        ),
        (
            "wave-7",
            "Wave-7",
            "2026-11-26",
            "148 corridas FP32, Wave-7G v2 y auditoría ML4T DSR/PBO",
            "dia_a_dia",
            r"Capítulo 18|Wave-7",
        ),
        (
            "wave-8",
            "Wave-8",
            "2026-11-26",
            "Geometría Gauge de Riemann y Arena RL 10 paradigmas",
            "dia_a_dia",
            r"Capítulo 19|Capítulo 20|Wave-8",
        ),
        (
            "wave-9",
            "Wave-9",
            "2026-11-27",
            "Cobertura equitativa US/CN 2000-2023 y Master v9",
            "dia_a_dia",
            r"Capítulo 21|Ola 9",
        ),
        (
            "wave-10",
            "Wave-10",
            "2026-11-27",
            "Dual-Era Master v10 (1926-2023 continuo) y QA extrema",
            "dia_a_dia",
            r"Capítulo 22|Ola 10",
        ),
        (
            "wave-11",
            "Wave-11",
            "2026-11-28",
            "OMNI_5FAM_APEX, CRYPTO 24/7 y escalado live 500M / 1B",
            "memoria_1",
            r"Wave-11",
        ),
        (
            "v14-10h",
            "V14 · 10h",
            "2026-11-29",
            "Auditoría Astra 73 IDs, campaña DGX 10,17h y Dataset v13",
            "dia_a_dia",
            r"§22\.12|§22\.11|10\.17h",
        ),
        (
            "v15-w1",
            "V15 W1",
            "2026-12-02",
            "Blueprint Beyond-SOTA, 9 repos clean-room y SSA dual",
            "memoria_2",
            r"1\. Visión|13\. Diseños|18\. Subquadratic",
        ),
        (
            "v15-w2",
            "V15 W2",
            "2026-12-04",
            "DS1/DS2 bitemporales, FM-8 128 cubetas y CUDA Graphs",
            "memoria_2",
            r"16\. Auditoría Forense|2\. Explotación",
        ),
        (
            "v15-w3",
            "V15 W3",
            "2026-12-07",
            "35 innovaciones Wave-3, 22 invariantes y 212 cubins",
            "dia_a_dia",
            r"Capítulo 23|Wave-3",
        ),
        (
            "v15-w4",
            "V15 W4",
            "2026-12-09",
            "Wave-4 geometría, Triton FP32 SF-Muon+BEMA (.ftz=0)",
            "dossier_wave4",
            r"Parte III|Parte II|Wave-4",
        ),
        (
            "v15-35ep-4b",
            "35 ép · 1B · 4B",
            "2026-12-09",
            "Recibo #3240: 35-ep F1..F5, 1B_F1/F5 live y 4.0B Blackwell",
            "dossier_wave4",
            r"Parte VIII|Parte IV|Recibos GPU|500M",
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
