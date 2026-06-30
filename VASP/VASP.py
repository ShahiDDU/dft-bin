#!/usr/bin/env python3
"""
vasp_incar_workflow_ai.py

Interactive VASP INCAR builder + workflow generator for:
- Bulk relaxation (ions-only / full cell) with optional external pressure (PSTRESS)
- Surface/slab relaxation with dipole correction (LDIPOL/IDIPOL)
- Static SCF
- DOS (non-self-consistent from CHGCAR: ICHARG=11) + projected DOS (LORBIT)
- Band structure (non-self-consistent from CHGCAR: ICHARG=11) including SOC + magnetic (LSORBIT)

Plus:
- Online tag explorer (pulls tag list + basic help from official VASP Wiki; cached)
- Optional AI assistant via OpenAI Responses API (bring your own OPENAI_API_KEY)

No third‑party Python deps required (stdlib only).

========================
SECURITY / AUTH NOTES
========================
- You cannot embed a "ChatGPT account" (email/password) into a script safely.
- For AI features, use an OpenAI API key:
    export OPENAI_API_KEY="..."
  (do NOT hardcode keys in the script; do NOT commit keys to git)
- The OpenAI API is billed separately from ChatGPT subscriptions.

========================
Files this script can write
========================
- Single INCAR: INCAR and INCAR.annotated
- Workflow directories, e.g.:
    00_relax/INCAR
    01_static/INCAR
    02_dos/INCAR
    03_band/INCAR

Run:
  python vasp_incar_workflow_ai.py

Offline mode:
  python vasp_incar_workflow_ai.py --offline

Refresh wiki cache:
  python vasp_incar_workflow_ai.py --refresh-cache
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import stat
import re
import sys
import subprocess
import time
import urllib.parse
import urllib.request
import urllib.error
from dataclasses import dataclass, field
import dataclasses
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# -----------------------------
# VASP Wiki config + cache
# -----------------------------

VASP_WIKI_BASE = "https://www.vasp.at/wiki"
VASP_WIKI_API = VASP_WIKI_BASE.rstrip("/") + "/api.php"
VASP_WIKI_PAGE = VASP_WIKI_BASE.rstrip("/") + "/index.php/{}"

CACHE_PATH_DEFAULT = Path.home() / ".vasp_incar_cache.json"
OPTIONS_DB_PATH_DEFAULT = Path.home() / ".vasp_incar_options_db.json"
CACHE_MAX_AGE_DAYS = 30

USER_AGENT = "vasp_incar_workflow_ai/1.0 (interactive INCAR wizard; contact: none)"


# -----------------------------
# Terminal helpers
# -----------------------------

def hr(char: str = "-", n: int = 80) -> str:
    return char * n


def ask(prompt: str, default: Optional[str] = None) -> str:
    if default is not None:
        s = input(f"{prompt} [{default}]: ").strip()
        return s if s != "" else default
    return input(f"{prompt}: ").strip()


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    d = "Y/n" if default else "y/N"
    while True:
        s = input(f"{prompt} ({d}): ").strip().lower()
        if s == "":
            return default
        if s in ("y", "yes"):
            return True
        if s in ("n", "no"):
            return False
        print("Please answer y or n.")


def ask_int(prompt: str, default: Optional[int] = None, minv: Optional[int] = None, maxv: Optional[int] = None) -> int:
    while True:
        s = ask(prompt, str(default) if default is not None else None)
        try:
            v = int(s)
        except ValueError:
            print("Please enter an integer.")
            continue
        if minv is not None and v < minv:
            print(f"Value must be >= {minv}.")
            continue
        if maxv is not None and v > maxv:
            print(f"Value must be <= {maxv}.")
            continue
        return v


def ask_float(prompt: str, default: Optional[float] = None) -> float:
    while True:
        s = ask(prompt, str(default) if default is not None else None)
        try:
            return float(s.replace("D", "E").replace("d", "e"))
        except ValueError:
            print("Please enter a number.")


def choose(prompt: str, options: Sequence[Tuple[str, Any, str]], default_index: int = 0) -> Any:
    """
    options: (label, value, help)
    returns: selected value
    """
    print(prompt)
    for i, (label, _, helptext) in enumerate(options, start=1):
        print(f"  {i:2d}) {label}")
        if helptext:
            print(f"      {helptext}")
    while True:
        s = ask(f"Select 1-{len(options)}", str(default_index + 1))
        if s.strip().lower() in ("q", "quit", "exit"):
            raise SystemExit(0)
        try:
            idx = int(s) - 1
        except ValueError:
            print("Please enter a number.")
            continue
        if 0 <= idx < len(options):
            return options[idx][1]
        print("Out of range.")


# -----------------------------
# Wiki client + cache objects
# -----------------------------

def http_get_json(url: str, params: Dict[str, str], timeout: int = 30) -> Dict[str, Any]:
    query = urllib.parse.urlencode(params)
    full = url + ("&" if "?" in url else "?") + query
    req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
    return json.loads(raw)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._chunks: List[str] = []
        self._skip = False

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag in ("script", "style"):
            self._skip = True
        if tag in ("p", "br", "li", "h1", "h2", "h3", "tr", "td"):
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip = False
        if tag in ("p", "li", "h1", "h2", "h3", "tr"):
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._chunks.append(data)

    def text(self) -> str:
        s = "".join(self._chunks)
        s = re.sub(r"[ \t]+", " ", s)
        s = re.sub(r"\n{3,}", "\n\n", s)
        return s.strip()


@dataclass
class WikiTagInfo:
    page_title: str
    incar_tag: str
    vtype: Optional[str] = None
    default: Optional[str] = None
    description: Optional[str] = None
    url: Optional[str] = None
    fetched_at: Optional[float] = None
    # Extra cached details (optional; populated when online)
    text_excerpt: Optional[str] = None     # plain-text excerpt from the wiki page
    tables: Optional[List[List[List[str]]]] = None  # extracted wikitable(s): table[row][col]
    option_map: Optional[Dict[str, Any]] = None  # auto-detected value→meaning mapping
    option_map_sources: Optional[List[Dict[str, Any]]] = None  # table/column metadata
    option_map_confidence: Optional[float] = None  # heuristic confidence 0..1


@dataclass
class Cache:
    tags: List[str] = field(default_factory=list)  # wiki page titles
    taginfo: Dict[str, WikiTagInfo] = field(default_factory=dict)
    fetched_at: float = 0.0



def _wiki_taginfo_from_dict(d: Dict[str, Any]) -> WikiTagInfo:
    """
    Build WikiTagInfo from a dict while ignoring unknown keys (for forward/backward compatible caches).
    """
    allowed = {f.name for f in dataclasses.fields(WikiTagInfo)}  # type: ignore[attr-defined]
    filtered = {k: v for k, v in d.items() if k in allowed}
    return WikiTagInfo(**filtered)

def load_cache(path: Path) -> Cache:
    if not path.exists():
        return Cache()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        c = Cache(
            tags=data.get("tags", []),
            fetched_at=float(data.get("fetched_at", 0.0)),
            taginfo={},
        )
        for k, v in data.get("taginfo", {}).items():
            if isinstance(v, dict):
                c.taginfo[k] = _wiki_taginfo_from_dict(v)
        return c
    except Exception:
        return Cache()


def save_cache(path: Path, cache: Cache) -> None:
    data = {
        "tags": cache.tags,
        "fetched_at": cache.fetched_at,
        "taginfo": {k: vars(v) for k, v in cache.taginfo.items()},
    }
    try:
        path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    except OSError as exc:
        print(f"WARNING: could not write VASP wiki cache {path}: {exc}", file=sys.stderr)


# -----------------------------
# Options DB (Value → Meaning) for all tags
# -----------------------------

def load_options_db(path: Path) -> Dict[str, Any]:
    """
    Load an options DB JSON file. Supported formats:
      A) {"tags": {"TAG": {"options": {...}}}, ...}
      B) {"TAG": {"value": "meaning", ...}, ...}  (legacy/simple mapping)
    Returns a dict with at least {"tags": {...}}.
    """
    if not path.exists():
        return {"tags": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "tags" in data and isinstance(data["tags"], dict):
            return data
        # legacy: plain mapping
        if isinstance(data, dict):
            # if values look like dicts, wrap
            tags: Dict[str, Any] = {}
            for k, v in data.items():
                if isinstance(v, dict) and "options" in v:
                    tags[k] = v
                elif isinstance(v, dict):
                    tags[k] = {"options": v}
            return {"tags": tags}
    except Exception:
        pass
    return {"tags": {}}

def save_options_db(path: Path, db: Dict[str, Any]) -> None:
    path.write_text(json.dumps(db, indent=2, sort_keys=True), encoding="utf-8")


def extract_option_map_from_tag_options(html: str, tag: str) -> Dict[str, str]:
    """Extract a Value→Meaning option map from the 'Tag options' section (bulleted lists).

    Many VASP wiki pages describe discrete options as bullet points rather than wikitables
    (e.g. ISMEAR, ALGO, IBRION, etc.). This helper scans the HTML for the "Tag options"
    heading and then parses subsequent <li> items for patterns like:

        TAG = VALUE : Meaning ...

    Notes
    -----
    - Only '=' options with a ':' meaning separator are returned.
      Range-like conditions (e.g. TAG > 0) are ignored because they cannot be safely auto-selected.
    - Pure-stdlib implementation (no BeautifulSoup dependency).
    - Heuristic by design: returns {} if nothing confident is found.
    """
    tag_u = tag.strip().upper()
    if not html or not tag_u:
        return {}

    class _TagOptionsExtractor(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.in_heading = False
            self.heading_buf: List[str] = []
            self.tagopt_level: Optional[int] = None
            self.in_tagopts = False

            self.in_li = False
            self.li_buf: List[str] = []
            self.items: List[str] = []

        def handle_starttag(self, tagname: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
            tn = tagname.lower()
            if tn in ("h2", "h3", "h4"):
                # If we're already in Tag options, a new heading of same-or-higher level ends the section
                lvl = int(tn[1])
                if self.in_tagopts and self.tagopt_level is not None and lvl <= self.tagopt_level:
                    self.in_tagopts = False
                self.in_heading = True
                self.heading_buf = []
                self._current_heading_level = lvl  # type: ignore[attr-defined]
            elif tn == "li" and self.in_tagopts:
                self.in_li = True
                self.li_buf = []

        def handle_endtag(self, tagname: str) -> None:
            tn = tagname.lower()
            if tn in ("h2", "h3", "h4") and self.in_heading:
                self.in_heading = False
                heading_text = re.sub(r"\s+", " ", "".join(self.heading_buf)).strip()
                lvl = getattr(self, "_current_heading_level", None)
                if heading_text.lower() == "tag options" and isinstance(lvl, int):
                    self.in_tagopts = True
                    self.tagopt_level = lvl
            elif tn == "li" and self.in_li:
                self.in_li = False
                item = re.sub(r"\s+", " ", "".join(self.li_buf)).strip()
                if item:
                    self.items.append(item)

        def handle_data(self, data: str) -> None:
            if self.in_heading:
                self.heading_buf.append(data)
            elif self.in_li:
                self.li_buf.append(data)

    try:
        parser = _TagOptionsExtractor()
        parser.feed(html)
    except Exception:
        return {}

    option_map: Dict[str, str] = {}

    for line in parser.items:
        # Typical pattern: "ISMEAR = -5 : Tetrahedron method ..."
        m = re.match(rf"^{re.escape(tag_u)}\s*=\s*([^:]+?)\s*:\s*(.+)$", line, flags=re.IGNORECASE)
        if not m:
            continue
        raw_vals = m.group(1).strip()
        meaning = m.group(2).strip()

        # Split multiple values if present (|, comma, or 'or')
        parts = re.split(r"\s*(?:\||,|\bor\b)\s*", raw_vals)
        for v in parts:
            v = v.strip()
            if not v:
                continue
            # Keep only compact scalar-ish tokens (avoid long phrases)
            if len(v) > 20:
                continue
            option_map[v] = meaning

    # Require at least 2 options to be useful
    if len(option_map) < 2:
        return {}
    return option_map

def build_options_db_for_all_tags(
    titles: List[str],
    out_path: Path,
    delay_s: float = 0.8,
    force: bool = False,
    max_tables: int = 10,
) -> None:
    """
    Fetch each tag page (MediaWiki parse API), extract tables, auto-detect value→meaning columns,
    and write a merged options DB JSON to out_path.

    - titles: wiki page titles from Category:INCAR_tag (cached tag list)
    - delay_s: polite delay between requests
    - force: re-fetch even if tag already exists in DB
    """
    if not titles:
        print("No tag titles available. Refresh the wiki cache first (--refresh-cache).")
        return

    db = load_options_db(out_path)
    if "tags" not in db or not isinstance(db["tags"], dict):
        db = {"tags": {}}
    tags_db: Dict[str, Any] = db["tags"]

    db.setdefault("meta", {})
    db["meta"]["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    db["meta"]["source"] = f"{VASP_WIKI_BASE}/index.php/Category:INCAR_tag"
    db["meta"]["max_tables"] = max_tables

    done = 0
    total = len(titles)

    for i, title in enumerate(titles, start=1):
        incar_tag = incar_tag_from_page_title(title)
        if (not force) and (incar_tag in tags_db) and isinstance(tags_db[incar_tag], dict) and tags_db[incar_tag].get("options"):
            done += 1
            continue

        print(f"[{i}/{total}] Fetching {incar_tag} ...")
        entry: Dict[str, Any] = {
            "page_title": title,
            "url": VASP_WIKI_PAGE.format(urllib.parse.quote(title.replace(" ", "_"))),
        }
        try:
            html = fetch_tag_page_html_api(title)
            tables = extract_wikitables(html, max_tables=max_tables if max_tables > 0 else None)
            opt_map, sources, conf = build_option_map_from_tables(tables)
            # Fallback: options are sometimes listed under the "Tag options" bullet section (no wikitable).
            if not opt_map:
                opt_map = extract_option_map_from_tag_options(html, incar_tag) or {}
                if opt_map:
                    sources = [{"source": "Tag options (bullets)", "table_index": None, "value_col": None, "meaning_col": None}]
                    conf = 0.6
            entry["options"] = opt_map
            entry["sources"] = sources
            entry["confidence"] = conf
            entry["n_options"] = len(opt_map)
        except Exception as e:
            entry["error"] = str(e)

        tags_db[incar_tag] = entry
        done += 1

        # incremental save every tag (safer for long runs)
        save_options_db(out_path, db)

        # delay
        if delay_s and i < total:
            time.sleep(float(delay_s))

    print(f"Options DB written to {out_path} ({done} tags updated).")


def cache_is_stale(cache: Cache, max_age_days: int = CACHE_MAX_AGE_DAYS) -> bool:
    if cache.fetched_at <= 0:
        return True
    age_days = (time.time() - cache.fetched_at) / 86400.0
    return age_days > max_age_days


def incar_tag_from_page_title(title: str) -> str:
    return title.replace(" ", "_")


def fetch_all_incar_tag_titles() -> List[str]:
    titles: List[str] = []
    params: Dict[str, str] = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": "Category:INCAR_tag",
        "cmlimit": "500",
        "format": "json",
    }
    while True:
        data = http_get_json(VASP_WIKI_API, params)
        members = data.get("query", {}).get("categorymembers", [])
        for m in members:
            t = m.get("title")
            if t:
                titles.append(t)
        cont = data.get("continue")
        if not cont:
            break
        for k, v in cont.items():
            params[k] = str(v)
    titles = sorted(set(titles), key=str.lower)
    return titles



class _WikiTableExtractor(HTMLParser):
    """
    Extract MediaWiki 'wikitable' HTML tables into a Python list structure.
    tables -> List[table], where table is List[row], row is List[cell_text]
    """
    def __init__(self) -> None:
        super().__init__()
        self.tables: List[List[List[str]]] = []
        self._in_table = False
        self._capture_table = False
        self._current_table: List[List[str]] = []
        self._current_row: List[str] = []
        self._in_cell = False
        self._cell_chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag == "table":
            self._in_table = True
            cls = ""
            for k, v in attrs:
                if k == "class" and v:
                    cls = v
            # capture only wikitables to avoid nav/toc tables
            self._capture_table = ("wikitable" in cls)
            if self._capture_table:
                self._current_table = []
        elif tag == "tr" and self._in_table and self._capture_table:
            self._current_row = []
        elif tag in ("td", "th") and self._in_table and self._capture_table:
            self._in_cell = True
            self._cell_chunks = []
        elif tag == "br" and self._in_cell:
            self._cell_chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._in_cell and self._capture_table:
            text = "".join(self._cell_chunks)
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{2,}", "\n", text)
            text = text.strip()
            self._current_row.append(text)
            self._in_cell = False
            self._cell_chunks = []
        elif tag == "tr" and self._in_table and self._capture_table:
            # Keep non-empty rows
            if any(c.strip() for c in self._current_row):
                self._current_table.append(self._current_row)
            self._current_row = []
        elif tag == "table" and self._in_table:
            if self._capture_table and self._current_table:
                self.tables.append(self._current_table)
            self._in_table = False
            self._capture_table = False
            self._current_table = []

    def handle_data(self, data: str) -> None:
        if self._in_cell and self._capture_table:
            self._cell_chunks.append(data)


def fetch_tag_page_html_api(page_title: str, timeout: int = 30) -> str:
    """
    Fetch page HTML content via the MediaWiki API (more stable than scraping full HTML pages).
    """
    params: Dict[str, str] = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "format": "json",
    }
    data = http_get_json(VASP_WIKI_API, params, timeout=timeout)
    html = data.get("parse", {}).get("text", {}).get("*")
    if not isinstance(html, str) or not html.strip():
        raise RuntimeError("No HTML returned from MediaWiki API.")
    return html


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return parser.text()


def extract_wikitables(html: str, max_tables: Optional[int] = 3) -> List[List[List[str]]]:
    """
    Extract MediaWiki 'wikitable' HTML tables.
    If max_tables is None, return ALL extracted wikitables.
    """
    extractor = _WikiTableExtractor()
    extractor.feed(html)
    if max_tables is None:
        return extractor.tables
    return extractor.tables[:max_tables]


def make_text_excerpt(text: str, max_lines: int = 200, max_chars: int = 20000) -> str:
    """
    Build a readable excerpt of the wiki page text for terminal display.
    """
    lines = [ln.rstrip() for ln in text.splitlines()]
    # remove very short empty-leading noise
    lines2: List[str] = []
    for ln in lines:
        if not ln.strip():
            # keep at most one blank in a row
            if lines2 and lines2[-1] == "":
                continue
            lines2.append("")
        else:
            lines2.append(ln.strip())
    # cap by lines/chars
    out_lines: List[str] = []
    total = 0
    for ln in lines2:
        if len(out_lines) >= max_lines:
            break
        if total + len(ln) + 1 > max_chars:
            break
        out_lines.append(ln)
        total += len(ln) + 1
    excerpt = "\n".join(out_lines).strip()
    return excerpt

def render_table_markdown(table: List[List[str]], max_rows: int = 40) -> str:
    """
    Render a table (list of rows) as a Markdown-ish table for terminal output.
    """
    if not table:
        return ""
    rows = table[:max_rows]
    # normalize col count
    ncol = max(len(r) for r in rows)
    norm = [r + [""] * (ncol - len(r)) for r in rows]
    header = norm[0]
    body = norm[1:] if len(norm) > 1 else []
    # escape pipes
    def esc(s: str) -> str:
        return s.replace("|", "\\|")
    out: List[str] = []
    out.append("| " + " | ".join(esc(c) for c in header) + " |")
    out.append("| " + " | ".join(["---"] * ncol) + " |")
    for r in body:
        out.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(out)




# -----------------------------
# Option-map extraction (Value → Meaning) from wiki tables
# -----------------------------

_VALUE_HEADER_KEYWORDS = (
    "value", "option", "setting", "tag", "keyword", "functional", "algorithm", "mode", "name", "parameter", "flag"
)
_MEANING_HEADER_KEYWORDS = (
    "meaning", "description", "comment", "remarks", "explanation", "function", "effect", "notes", "purpose", "use"
)

_CODE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.+\-]+$")

def _norm_header(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _score_header(header: str, keywords: Tuple[str, ...]) -> float:
    h = _norm_header(header)
    if not h:
        return 0.0
    score = 0.0
    for kw in keywords:
        if kw in h:
            score += 1.0
    # bonus if header starts with keyword
    for kw in keywords:
        if h.startswith(kw):
            score += 0.5
    return score

def _col_stats(table: List[List[str]], col: int) -> Dict[str, float]:
    # compute stats on data rows (skip header row)
    data = [r[col] for r in table[1:] if col < len(r)]
    data = [re.sub(r"\s+", " ", (x or "").strip()) for x in data if (x or "").strip()]
    if not data:
        return {"avg_len": 0.0, "uniq_ratio": 0.0, "code_ratio": 0.0, "rows": 0.0}
    avg_len = sum(len(x) for x in data) / float(len(data))
    uniq_ratio = len(set(data)) / float(len(data)) if data else 0.0
    # code-like tokens ratio (helps detect enum columns)
    code_like = 0
    for x in data:
        # extract first token
        t = x.split()[0]
        if _CODE_TOKEN_RE.match(t):
            code_like += 1
    code_ratio = code_like / float(len(data))
    return {"avg_len": avg_len, "uniq_ratio": uniq_ratio, "code_ratio": code_ratio, "rows": float(len(data))}

def detect_value_meaning_columns(table: List[List[str]]) -> Optional[Dict[str, Any]]:
    """
    Heuristically detect which table columns represent (value, meaning).
    Returns dict with:
      value_col, meaning_col, confidence, header_row, headers
    or None if no reasonable mapping.
    """
    if not table or len(table) < 2:
        return None

    # normalize columns
    ncol = max(len(r) for r in table)
    norm = [r + [""] * (ncol - len(r)) for r in table]

    headers = norm[0]
    value_h = [_score_header(h, _VALUE_HEADER_KEYWORDS) for h in headers]
    meaning_h = [_score_header(h, _MEANING_HEADER_KEYWORDS) for h in headers]

    stats = [_col_stats(norm, i) for i in range(ncol)]

    best = None
    second = None

    for i in range(ncol):
        for j in range(ncol):
            if i == j:
                continue
            # header-driven base score
            score = 3.0 * value_h[i] + 3.0 * meaning_h[j]

            # heuristic: value col should be shorter and more "code-like"
            score += 2.0 * stats[i]["uniq_ratio"]
            score += 1.5 * stats[i]["code_ratio"]

            # heuristic: meaning col tends to be longer
            if stats[j]["avg_len"] > stats[i]["avg_len"]:
                score += 1.5
            score += min(2.0, stats[j]["avg_len"] / 60.0)

            # penalize if meaning col looks too code-like
            score -= 1.0 * stats[j]["code_ratio"]

            # favor simple 2-col tables in absence of headers
            if ncol == 2 and (value_h[i] + meaning_h[j]) == 0.0:
                score += 1.0 if (i == 0 and j == 1) else 0.2

            cand = {"value_col": i, "meaning_col": j, "score": score}

            if best is None or score > best["score"]:
                second = best
                best = cand
            elif second is None or score > second["score"]:
                second = cand

    if best is None:
        return None

    # compute confidence from separation
    best_score = float(best["score"])
    second_score = float(second["score"]) if second else 0.0
    if best_score <= 0.0:
        return None

    sep = (best_score - second_score) / best_score if best_score else 0.0
    # clamp
    confidence = max(0.0, min(1.0, 0.35 + 0.65 * sep))

    # If there is basically no signal (e.g. all empty), discard
    if stats[best["value_col"]]["rows"] < 1 or stats[best["meaning_col"]]["rows"] < 1:
        return None

    return {
        "value_col": int(best["value_col"]),
        "meaning_col": int(best["meaning_col"]),
        "confidence": confidence,
        "headers": headers,
    }

def _extract_value_tokens(value_cell: str) -> List[str]:
    """
    Try to extract clean individual tokens from a value cell.
    Example:
      "11 (DFT-D3)" -> ["11"]
      "PE, PS, RP" -> ["PE","PS","RP"]
      ".TRUE." -> [".TRUE."]
    """
    s = (value_cell or "").strip()
    s = re.sub(r"\s+", " ", s)
    if not s:
        return []

    # Split on newlines / commas / semicolons / slashes
    pieces = re.split(r"[\n,;/]+", s)
    toks: List[str] = []
    for p in pieces:
        p = p.strip()
        if not p:
            continue
        # capture leading token (before whitespace or '(')
        m = re.match(r"^([A-Za-z0-9_.+\-]+)", p)
        if m:
            lead = m.group(1).strip()
            # keep .TRUE./.FALSE. as-is
            if lead:
                toks.append(lead)
                continue
        # fallback: if space-separated code-like words
        words = p.split()
        if len(words) > 1 and all(_CODE_TOKEN_RE.match(w) for w in words):
            toks.extend(words)
        else:
            toks.append(p)

    # de-duplicate preserving order
    seen = set()
    out: List[str] = []
    for t in toks:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out

def build_option_map_from_tables(tables: Optional[List[List[List[str]]]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float]:
    """
    Choose ONE "best" table (highest-confidence) and extract a Value→Meaning mapping from it.

    Why best-only?
      Many VASP wiki pages contain multiple unrelated wikitables (history, examples, etc.).
      Merging across all of them can create noisy/conflicting "options". Selecting the single
      most confident value/meaning table usually produces a cleaner enum dictionary.

    Returns (option_map, sources, confidence)
      - option_map: Dict[value] -> meaning (string) OR list[str] if conflicting meanings within
                    the same table.
      - sources: one-entry list with table/column metadata for the chosen table (or empty).
      - confidence: confidence score (0..1) for the chosen table (0 if none).
    """
    option_map: Dict[str, Any] = {}
    sources: List[Dict[str, Any]] = []
    best_conf = 0.0

    if not tables:
        return option_map, sources, best_conf

    best: Optional[Dict[str, Any]] = None

    for ti, tbl in enumerate(tables, start=1):
        det = detect_value_meaning_columns(tbl)
        if not det:
            continue

        vcol = int(det["value_col"])
        mcol = int(det["meaning_col"])
        conf = float(det["confidence"])

        # Require minimal confidence to avoid garbage tables
        if conf < 0.25:
            continue

        tmp_map: Dict[str, Any] = {}

        for r in tbl[1:]:  # skip header
            if vcol >= len(r) or mcol >= len(r):
                continue
            vcell = (r[vcol] or "").strip()
            mcell = (r[mcol] or "").strip()
            if not vcell or not mcell:
                continue

            mcell = re.sub(r"\s+", " ", mcell)
            vals = _extract_value_tokens(vcell)

            for v in vals:
                if not v:
                    continue
                if v not in tmp_map:
                    tmp_map[v] = mcell
                else:
                    existing = tmp_map[v]
                    if existing == mcell:
                        continue
                    # If the same value appears multiple times in the same table with different
                    # meanings, keep both.
                    if isinstance(existing, list):
                        if mcell not in existing:
                            existing.append(mcell)
                    else:
                        tmp_map[v] = [existing, mcell]

        nopt = len(tmp_map)
        if nopt == 0:
            continue

        cand = {
            "table_index": ti,
            "value_col": vcol,
            "meaning_col": mcol,
            "confidence": conf,
            "headers": det.get("headers", []),
            "n_options": nopt,
            "option_map": tmp_map,
        }

        # Choose best by (confidence, number of options) to break ties.
        if best is None:
            best = cand
        else:
            if (cand["confidence"], cand["n_options"]) > (best["confidence"], best["n_options"]):
                best = cand

    if best is None:
        return option_map, sources, best_conf

    option_map = best["option_map"]
    best_conf = float(best["confidence"])
    sources = [{
        "table_index": int(best["table_index"]),
        "value_col": int(best["value_col"]),
        "meaning_col": int(best["meaning_col"]),
        "confidence": float(best["confidence"]),
        "headers": best.get("headers", []),
        "n_options": int(best.get("n_options", len(option_map))),
    }]

    return option_map, sources, best_conf

def choose_from_option_map(tag: str, option_map: Dict[str, Any]) -> str:
    """
    Interactive selection from a Value→Meaning mapping.
    Handles large maps via filtering.
    Returns the selected value token.
    """
    keys = sorted(option_map.keys(), key=lambda x: (len(str(x)), str(x).lower()))
    if not keys:
        return ""

    while True:
        print("")
        print(f"Auto-detected options for {tag}: {len(keys)} values.")
        if len(keys) > 50:
            filt = ask("Filter (substring in value/meaning) (blank shows first 50)", "")
            if filt.strip():
                fu = filt.strip().lower()
                keys2 = []
                for k in keys:
                    m = option_map.get(k, "")
                    ms = " ".join(m) if isinstance(m, list) else str(m)
                    if fu in str(k).lower() or fu in ms.lower():
                        keys2.append(k)
                if not keys2:
                    print("No matches. Try another filter.")
                    continue
                keys_view = keys2[:50]
            else:
                keys_view = keys[:50]
        else:
            keys_view = keys

        opts: List[Tuple[str, str, str]] = []
        for k in keys_view:
            m = option_map.get(k, "")
            ms = " / ".join(m) if isinstance(m, list) else str(m)
            # truncate help text a bit for terminal
            if len(ms) > 90:
                ms = ms[:87] + "..."
            opts.append((str(k), str(k), ms))

        opts.append(("Manual entry", "__MANUAL__", "Type value manually"))
        choice = choose(f"Select a value for {tag}", opts, default_index=0)
        if choice == "__MANUAL__":
            val = ask(f"Enter {tag} value", "")
            return val.strip()
        return str(choice).strip()

def fetch_tag_page_text(page_title: str, timeout: int = 30) -> str:
    url = VASP_WIKI_PAGE.format(urllib.parse.quote(page_title.replace(" ", "_")))
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        html = r.read().decode("utf-8", errors="replace")
    parser = _TextExtractor()
    parser.feed(html)
    return parser.text()


def parse_tag_info_from_text(page_title: str, text: str) -> WikiTagInfo:
    incar_tag_guess = incar_tag_from_page_title(page_title)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    head = lines[:250]

    type_re = re.compile(r"^([A-Z0-9_\/]+)\s*=\s*\[([^\]]+)\]\s*$")
    default_re = re.compile(r"^Default:\s*(.+)$")
    desc_re = re.compile(r"^Description:\s*(.+)$")

    found_tag = None
    vtype = None
    default = None
    desc = None

    for ln in head:
        mt = type_re.match(ln)
        if mt:
            found_tag = mt.group(1).strip()
            vtype = mt.group(2).strip()
            break

    for ln in head:
        md = default_re.match(ln)
        if md and default is None:
            default = md.group(1).strip()
        ms = desc_re.match(ln)
        if ms and desc is None:
            desc = ms.group(1).strip()

    incar_tag = found_tag if found_tag else incar_tag_guess
    return WikiTagInfo(
        page_title=page_title,
        incar_tag=incar_tag,
        vtype=vtype,
        default=default,
        description=desc,
        url=VASP_WIKI_PAGE.format(urllib.parse.quote(page_title.replace(" ", "_"))),
        fetched_at=time.time(),
    )


def get_tag_info(cache: Cache, page_title: str, online: bool = True) -> WikiTagInfo:
    incar_tag = incar_tag_from_page_title(page_title)
    if incar_tag in cache.taginfo:
        return cache.taginfo[incar_tag]

    info = WikiTagInfo(
        page_title=page_title,
        incar_tag=incar_tag,
        url=VASP_WIKI_PAGE.format(urllib.parse.quote(page_title.replace(" ", "_"))),
    )

    if online:
        try:
            # Prefer MediaWiki API (page content only) and also extract option tables
            html = fetch_tag_page_html_api(page_title)
            text = html_to_text(html)
            info = parse_tag_info_from_text(page_title, text)
            # Cache extra details for offline use
            info.text_excerpt = make_text_excerpt(text)
            info.tables = extract_wikitables(html, max_tables=3)
            # Build a value→meaning option map from (more) tables for auto-suggestions
            all_tables = extract_wikitables(html, max_tables=10)
            info.option_map, info.option_map_sources, info.option_map_confidence = build_option_map_from_tables(all_tables)
            if not info.option_map:
                info.option_map = extract_option_map_from_tag_options(html, info.incar_tag) or {}
                if info.option_map and not prefer_enum:
                    info.option_map_sources = ["Tag options (bullets)"]
                    info.option_map_confidence = 0.6

        except Exception as e:
            # Fallback: try scraping full HTML page
            try:
                text = fetch_tag_page_text(page_title)
                info = parse_tag_info_from_text(page_title, text)
                info.text_excerpt = make_text_excerpt(text)
            except Exception as e2:
                info.description = f"(Could not fetch wiki page: {e}; fallback failed: {e2})"

    cache.taginfo[info.incar_tag] = info
    return info


# -----------------------------
# POSCAR/POTCAR helpers
# -----------------------------

_ENMAX_RE = re.compile(r"ENMAX\s*=\s*([0-9.]+)")
_INT_RE = re.compile(r"^-?\d+$")


def parse_potcar_enmax(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    vals: List[float] = []
    try:
        for ln in path.read_text(errors="ignore").splitlines():
            m = _ENMAX_RE.search(ln)
            if m:
                try:
                    vals.append(float(m.group(1)))
                except ValueError:
                    pass
    except Exception:
        return None
    return max(vals) if vals else None


def parse_poscar_symbols_counts_nions(path: Path) -> Tuple[List[str], List[int], int]:
    lines = [ln.strip() for ln in path.read_text(errors="ignore").splitlines() if ln.strip()]
    if len(lines) < 7:
        raise ValueError("POSCAR too short.")

    l5 = lines[5].split()
    l6 = lines[6].split()

    def parse_counts(tokens: Sequence[str]) -> List[int]:
        if not all(_INT_RE.match(t) for t in tokens):
            raise ValueError("Counts line not integer.")
        return [int(t) for t in tokens]

    symbols: List[str] = []
    counts: List[int]
    if all(_INT_RE.match(t) for t in l5):
        counts = parse_counts(l5)
    else:
        symbols = l5
        counts = parse_counts(l6)

    nions = sum(counts)
    return symbols, counts, nions


# -----------------------------
# INCAR state + writing
# -----------------------------

@dataclass
class IncarState:
    tags: Dict[str, str] = field(default_factory=dict)       # TAG -> raw string
    comments: Dict[str, str] = field(default_factory=dict)   # TAG -> comment

    def set(self, tag: str, value: Any, comment: str = "") -> None:
        """Set an INCAR tag.

        value can be str/int/float/bool. Booleans are written in VASP format:
          True  -> .TRUE.
          False -> .FALSE.
        """
        tag_u = tag.strip().upper()

        # Normalize value to a safe INCAR string.
        if isinstance(value, bool):
            v = ".TRUE." if value else ".FALSE."
        elif value is None:
            v = ""
        else:
            v = str(value)

        self.tags[tag_u] = v.strip()
        if comment:
            self.comments[tag_u] = comment

    def delete(self, tag: str) -> None:
        tag_u = tag.strip().upper()
        self.tags.pop(tag_u, None)
        self.comments.pop(tag_u, None)

    def merge(self, other: "IncarState", overwrite: bool = True) -> None:
        for k, v in other.tags.items():
            if overwrite or k not in self.tags:
                self.tags[k] = v
        for k, c in other.comments.items():
            if overwrite or k not in self.comments:
                self.comments[k] = c

    def pretty_print(self) -> None:
        keys = sorted(self.tags.keys())
        if not keys:
            print("(no tags set)")
            return
        for k in keys:
            c = self.comments.get(k, "")
            if c:
                print(f"{k:12s} = {self.tags[k]:25s}  ! {c}")
            else:
                print(f"{k:12s} = {self.tags[k]}")

    def render(self, annotated: bool = False) -> str:
        keys = sorted(self.tags.keys())
        out: List[str] = []
        out.append("! INCAR generated by vasp_incar_workflow_ai.py")
        out.append("! VASP ignores text after '!' or '#'.")
        out.append("")
        for k in keys:
            if annotated and k in self.comments and self.comments[k]:
                out.append(f"! {self.comments[k]}")
            out.append(f"{k} = {self.tags[k]}")
        out.append("")
        return "\n".join(out)


def write_incar_files(state: IncarState, out_path: Path) -> None:
    out_path.write_text(state.render(annotated=False), encoding="utf-8")
    out_path.with_suffix(out_path.suffix + ".annotated").write_text(state.render(annotated=True), encoding="utf-8")


# -----------------------------
# Common enumerated options (for interactive prompting)
# -----------------------------

# INCAR-ready strings are stored as values
ENUM_OPTIONS: Dict[str, List[Tuple[str, str, str]]] = {
    # General accuracy / grids
    "PREC": [
            ("Low", "Low", "Fastest; lowest FFT/grid accuracy (use with caution)"),
            ("Normal", "Normal", "Faster; standard accuracy for many systems"),
            ("Accurate (recommended)", "Accurate", "Good default for most relaxations/static"),
            ("High", "High", "More expensive; can help stress/cell relax"),
        ],
    "LREAL": [
        ("Auto", "Auto", "VASP chooses for speed/accuracy"),
        (".FALSE.", ".FALSE.", "More accurate (small/medium cells)"),
        (".TRUE.", ".TRUE.", "Forces real-space projection (rare)"),
    ],

    # Ionic relaxation controls
    "ISIF": [
        ("2 (ions only, fixed cell)", "2", "Relax ions; keep cell fixed (typical for slabs)"),
        ("3 (ions + shape + volume)", "3", "Full variable-cell relaxation (bulk)"),
        ("4 (ions + shape, fixed volume)", "4", "Relax ions + cell shape; fixed volume"),
        ("6 (ions + volume, fixed shape)", "6", "Relax ions + volume; fixed shape"),
        ("7 (volume only, no ions)", "7", "Relax volume only; no ionic updates"),
    ],
    "IBRION": [
            ("-1 (no ionic updates)", "-1", "Static; do not move ions (use NSW=0)"),
            ("0 (molecular dynamics)", "0", "MD"),
            ("1 (quasi-Newton)", "1", "Often good near the minimum"),
            ("2 (conjugate gradient)", "2", "Robust geometry optimization default"),
            ("3 (damped MD / steepest descent)", "3", "Can help if far from minimum"),
            ("5 (finite-diff phonons)", "5", "Vibrational frequencies via finite differences"),
            ("6 (finite-diff phonons, alt)", "6", "Finite differences (newer)"),
            ("7 (DFPT phonons)", "7", "Density functional perturbation theory"),
            ("8 (DFPT phonons + symmetry)", "8", "DFPT with symmetry reduction"),
            ("44 (improved dimer method)", "44", "Saddle point search / transition states (see VASP wiki)"),
        ],

    # Occupations / smearing (see VASP wiki: ISMEAR + Smearing technique)
    "ISMEAR": [
        ("-15 (tetra + Blöchl + Fermi-Dirac)", "-15", "Tetrahedron + Blöchl corr. with FD smearing (SIGMA)"),
        ("-14 (tetra + Fermi-Dirac)", "-14", "Tetrahedron method with FD smearing (SIGMA)"),
        ("-5 (tetra + Blöchl, no smearing)", "-5", "Accurate DOS / energies; needs a Γ-centered k-mesh"),
        ("-4 (tetra, no smearing)", "-4", "Tetrahedron method; needs a Γ-centered k-mesh"),
        ("-3 (loop SMEARINGS)", "-3", "Compare smearings; cannot be combined with ionic relaxations"),
        ("-2 (fixed occupancies)", "-2", "Keep occupancies fixed (via WAVECAR or FERWE/FERDO)"),
        ("-1 (Fermi-Dirac)", "-1", "Often used for metals (static); SIGMA is smearing width"),
        ("0 (Gaussian)", "0", "Safe default if you don't know metal vs insulator"),
        ("1 (Methfessel-Paxton order 1)", "1", "Typical for metal relaxations; choose SIGMA carefully"),
        ("2 (Methfessel-Paxton order 2)", "2", "Sometimes used for metals; choose SIGMA carefully"),
        ("Methfessel-Paxton custom order (>0)", "__MP_ORDER__", "Enter a positive integer order (3,4,...)"),
    ],
    "SIGMA": [
        ("0.01", "0.01", "Very small smearing (e.g., insulators, post-processing)"),
        ("0.03", "0.03", "Lower end of 'safe' range for unknown systems"),
        ("0.05", "0.05", "Common default for semiconductors/unknown"),
        ("0.10", "0.1", "Moderate smearing"),
        ("0.20", "0.2", "Common for metals (also VASP default)"),
        ("0.30", "0.3", "Large smearing (use with caution)"),
        ("Custom (enter value)", "__CUSTOM_FLOAT__", "Enter a custom SIGMA in eV"),
    ],

    # Electronic minimization algorithm (ALGO)
    "ALGO": [
            ("Normal (recommended)", "Normal", "Default; robust (blocked Davidson)"),
            ("Fast", "Fast", "Often faster; mix of Davidson + RMM-DIIS"),
            ("VeryFast", "VeryFast", "RMM-DIIS (fast but sometimes less stable)"),
            ("All (robust)", "All", "More robust; can help difficult SCF"),
            ("Damped", "Damped", "Damped algorithm; can help tough cases"),
            ("Conjugate", "Conjugate", "Conjugate-gradient electronic minimization (see VASP wiki)"),
            ("Subrot", "Subrot", "Subspace rotation (advanced; see VASP wiki)"),
            ("Exact", "Exact", "Exact diagonalization (expensive; small systems)"),
            ("None", "None", "No electronic minimization (special cases)"),
        ],

    # Spin
    "ISPIN": [
        ("1 (non-spin-polarized)", "1", "No spin polarization (non-magnetic)"),
        ("2 (spin-polarized)", "2", "Collinear spin polarization; set MAGMOM"),
    ],

    # Dispersion (vdW)
    "IVDW": [
        ("0 (none)", "0", "No dispersion correction"),
        ("11 (DFT-D3, zero damping)", "11", "Grimme D3 (no damping)"),
        ("12 (DFT-D3, BJ damping)", "12", "Grimme D3 (Becke–Johnson damping)"),
        ("1 (DFT-D2)", "1", "Grimme D2"),
        ("10 (DFT-D2, alt)", "10", "Grimme D2 (alternative switch)"),
        ("2 (TS)", "2", "Tkatchenko–Scheffler"),
        ("20 (TS, alt)", "20", "Tkatchenko–Scheffler (alternative switch)"),
        ("21 (TS iterative Hirshfeld)", "21", "TS with iterative Hirshfeld"),
        ("202 (MBD@rsSCS)", "202", "Many-body dispersion @ rsSCS"),
        ("263 (MBD@rSC/FI)", "263", "Many-body dispersion @ rSC/FI"),
        ("3 (DFT-ulg)", "3", "DFT-ulg dispersion"),
        ("4 (dDsC)", "4", "dDsC dispersion"),
        ("13 (DFT-D4, external)", "13", "DFT-D4 (requires external package)"),
        ("14 (libMBD, external)", "14", "libMBD (requires external libMBD)"),
    ],

    # Symmetry
    "ISYM": [
        ("-1 (symmetry completely off)", "-1", "No symmetry, no symmetrization"),
        ("0 (no symmetry operations)", "0", "Disable symmetry ops (common for SOC/noncollinear)"),
        ("2 (default for GGA)", "2", "Standard symmetry for non-SOC GGA"),
    ],

    # Starting charge / wavefunction
    "ISTART": [
        ("0 (new)", "0", "Start from scratch"),
        ("1 (continue from WAVECAR)", "1", "Read WAVECAR if present"),
        ("2 (continue, same cutoff)", "2", "Read WAVECAR; assumes same ENCUT"),
    ],
    "ICHARG": [
            ("2 (default; atomic superposition)", "2", "SCF starting from atomic superposition (typical)"),
            ("1 (read CHGCAR and continue SCF)", "1", "Start from CHGCAR then update self-consistently"),
            ("0 (from WAVECAR/CHGCAR if present)", "0", "Reconstruct charge from existing files (see VASP wiki)"),
            ("10 (keep charge density fixed)", "10", "Constant charge density (special cases; see VASP wiki)"),
            ("11 (NSCF; keep charge fixed)", "11", "Non-self-consistent (DOS/BANDS/OPTICS after SCF; needs CHGCAR)"),
        ],

    # Output / projected DOS
    "LORBIT": [
        ("11 (recommended)", "11", "PDOS/PROCAR with PAW projectors"),
        ("10", "10", "Older style output"),
        ("12", "12", "More detailed (can be large)"),
    ],
}



def choose_from_enum(tag: str, prompt: Optional[str] = None, default_value: Optional[str] = None) -> str:
    """Choose a value for TAG from ENUM_OPTIONS (if available)."""
    tag_u = tag.strip().upper()
    if tag_u not in ENUM_OPTIONS:
        raise KeyError(f"No enum options registered for tag: {tag_u}")
    opts = [(lbl, val, helptext) for (lbl, val, helptext) in ENUM_OPTIONS[tag_u]]
    if prompt is None:
        prompt = f"Choose value for {tag_u}"
    default_idx = 0
    if default_value is not None:
        for i, (_, v, _) in enumerate(opts):
            if str(v).upper() == str(default_value).upper():
                default_idx = i
                break
    picked = choose(prompt, opts, default_index=default_idx)
    return str(picked)


def choose_ismear(prompt: str, default: int) -> int:
    """Interactive helper for ISMEAR with full options + Methfessel-Paxton custom order."""
    picked = choose_from_enum("ISMEAR", prompt=prompt, default_value=str(default))
    if picked == "__MP_ORDER__":
        order = ask_int("Methfessel-Paxton order (>0)", max(3, int(default) if int(default) > 0 else 3), minv=1)
        return int(order)
    try:
        return int(picked)
    except ValueError:
        # Fall back to a safe value
        return int(default)


def choose_sigma(prompt: str, default: float) -> float:
    """Interactive helper for SIGMA with common suggestions + custom."""
    # Map default float to the closest suggested string (if possible)
    default_str = f"{default:g}"
    picked = choose_from_enum("SIGMA", prompt=prompt, default_value=default_str)
    if picked == "__CUSTOM_FLOAT__":
        v = ask_float("SIGMA (eV)", float(default))
        return float(v)
    try:
        return float(str(picked).replace("D", "E").replace("d", "e"))
    except ValueError:
        return float(default)

def convert_pressure_to_kb(value: float, unit: str) -> float:
    """
    Convert pressure to kB (kBar) for VASP PSTRESS.
    - If unit == 'kB': return value
    - If unit == 'GPa': 1 GPa = 10 kB
    - If unit == 'kPa': 1 kPa = 1e-2 kB
    """
    u = unit.strip().lower()
    if u in ("kb", "kbar", "kbars"):
        return value
    if u in ("gpa",):
        return value * 10.0
    if u in ("kpa",):
        return value * 0.01
    raise ValueError(f"Unknown pressure unit: {unit}")


# -----------------------------
# Preset builders (return IncarState)
# -----------------------------

def base_accuracy_state(encut: int, prec: str, lreal: str, addgrid: bool, lasph: bool) -> IncarState:
    s = IncarState()
    s.set("ENCUT", str(encut), "Plane-wave cutoff (eV)")
    s.set("PREC", prec, "Precision / FFT grids")
    s.set("LREAL", lreal, "Projection operators")
    s.set("ADDGRID", ".TRUE." if addgrid else ".FALSE.", "Additional support grid")
    s.set("LASPH", ".TRUE." if lasph else ".FALSE.", "Non-spherical PAW corrections")
    return s


def electronic_relax_state(ediff: float, nelm: int, nelmin: int, ismear: int, sigma: float) -> IncarState:
    s = IncarState()
    s.set("EDIFF", f"{ediff:.1E}".replace("e", "E"), "SCF convergence (eV)")
    s.set("NELM", str(nelm), "Max SCF steps")
    s.set("NELMIN", str(nelmin), "Min SCF steps")
    s.set("ISMEAR", str(ismear), "Smearing method")
    s.set("SIGMA", f"{sigma:g}", "Smearing width (eV)")
    return s




def algo_state(algo: Optional[str]) -> IncarState:
    """
    Set ALGO (electronic minimization algorithm) if requested.
    Common values:
      - Normal: robust default (blocked Davidson + RMM-DIIS)
      - Fast: faster for many systems, can be less stable in difficult cases
      - VeryFast/Damped/All: niche; use only if you know you need them
    """
    s = IncarState()
    if algo:
        s.set("ALGO", algo, "Electronic minimization algorithm")
    return s


def mixing_state(lmaxmix: Optional[int]) -> IncarState:
    """
    Set LMAXMIX if requested (helps charge mixing stability for d/f or heavy elements).
    Typical:
      - 2 for sp systems
      - 4 for d systems
      - 6 for f systems / some heavy p-block (e.g., Bi)
    """
    s = IncarState()
    if lmaxmix is not None:
        s.set("LMAXMIX", int(lmaxmix), "Max l-quantum number for charge density mixing (d:4, f/heavy:6)")
    return s


def parallel_state(ncore: Optional[int], kpar: Optional[int]) -> IncarState:
    """
    Optional performance-related tags. These depend on your MPI ranks and k-point count:
      - NCORE: cores per orbital (rule-of-thumb ~ sqrt(NPROCS), must divide NPROCS)
      - KPAR : parallelize over k-points (must be <= number of k-points; divides MPI pool)
    """
    s = IncarState()
    if ncore is not None:
        s.set("NCORE", int(ncore), "Parallelization: cores per orbital (auto-sets NPAR in newer VASP)")
    if kpar is not None:
        s.set("KPAR", int(kpar), "Parallelization: k-point parallel groups (requires enough k-points)")
    return s

def xc_state(gga: Optional[str]) -> IncarState:
    s = IncarState()
    if gga:
        s.set("GGA", gga, "GGA functional selector")
    return s


def vdw_state(ivdw: int) -> IncarState:
    s = IncarState()
    if ivdw and int(ivdw) != 0:
        s.set("IVDW", str(ivdw), "Dispersion correction (DFT-D3 etc.)")
    return s


def io_state(lwave: bool, lcharg: bool, istart: int = 0, icharg: Optional[int] = None) -> IncarState:
    s = IncarState()
    s.set("ISTART", str(istart), "0 fresh, 1 restart from WAVECAR")
    if icharg is not None:
        s.set("ICHARG", str(icharg), "Charge density init / NSCF control")
    s.set("LWAVE", ".TRUE." if lwave else ".FALSE.", "Write WAVECAR")
    s.set("LCHARG", ".TRUE." if lcharg else ".FALSE.", "Write CHGCAR")
    return s


def relaxation_state(isif: int, ibrion: int, nsw: int, ediffg: float, potim: Optional[float] = None) -> IncarState:
    s = IncarState()
    s.set("ISIF", str(isif), "Relax degrees of freedom")
    s.set("IBRION", str(ibrion), "Ionic algorithm")
    s.set("NSW", str(nsw), "Max ionic steps")
    s.set("EDIFFG", f"{ediffg:g}", "Ionic convergence (negative => force)")
    if potim is not None:
        s.set("POTIM", f"{potim:g}", "Step scaling / timestep")
    return s


def static_state() -> IncarState:
    s = IncarState()
    s.set("IBRION", "-1", "Static (no ionic updates)")
    s.set("NSW", "0", "No ionic steps")
    return s


def dipole_slab_state(idipol: int = 3, ldipol: bool = True, dipol: Optional[str] = None) -> IncarState:
    s = IncarState()
    s.set("LDIPOL", ".TRUE." if ldipol else ".FALSE.", "Dipole correction (slabs/molecules)")
    s.set("IDIPOL", str(idipol), "Direction of dipole correction (1/2/3)")
    if dipol:
        s.set("DIPOL", dipol, "Center of dipole correction (optional)")
    return s


def pressure_state(pstress_kb: float) -> IncarState:
    s = IncarState()
    s.set("PSTRESS", f"{pstress_kb:g}", "External pressure in kB (kBar)")
    return s


def magnetism_collinear_state(ispin: int, magmom: Optional[str]) -> IncarState:
    s = IncarState()
    s.set("ISPIN", str(ispin), "1 nonmag, 2 collinear spin")
    if ispin == 2 and magmom:
        s.set("MAGMOM", magmom, "Initial moments (collinear)")
    return s


def soc_noncollinear_state(saxis: str, magmom_vec: Optional[str], isym: int, gga_compat_false: bool, lmaxmix: Optional[int]) -> IncarState:
    s = IncarState()
    s.set("LSORBIT", ".TRUE.", "Spin–orbit coupling (requires vasp_ncl)")
    s.set("LNONCOLLINEAR", ".TRUE.", "Noncollinear spinors (implied by SOC)")
    s.set("SAXIS", saxis, "Spin quantization axis")
    s.set("ISYM", str(isym), "Often set 0 or -1 for SOC to avoid symmetry issues")
    if gga_compat_false:
        s.set("GGA_COMPAT", ".FALSE.", "Recommended for noncollinear/SOC precision")
    if lmaxmix is not None:
        s.set("LMAXMIX", str(lmaxmix), "Mixer l (often 4 for d, 6 for f)")
    if magmom_vec:
        s.set("MAGMOM", magmom_vec, "Initial moments (3*NIONS)")
    return s


def dos_state(nedos: int, emin: Optional[float], emax: Optional[float], lorbit: int) -> IncarState:
    s = IncarState()
    s.set("NEDOS", str(nedos), "DOS grid points")
    if emin is not None:
        s.set("EMIN", f"{emin:g}", "Lower DOS energy bound (eV)")
    if emax is not None:
        s.set("EMAX", f"{emax:g}", "Upper DOS energy bound (eV)")
    s.set("LORBIT", str(lorbit), "Projected DOS / PROCAR output")
    return s


# -----------------------------
# Multi-step workflow generator
# -----------------------------

@dataclass
class WorkflowStep:
    name: str
    state: IncarState
    description: str = ""


def build_workflow_steps(
    system_kind: str,          # "bulk" or "slab"
    do_relax: bool,
    do_soc: bool,
    do_dos: bool,
    do_band: bool,
    common: Dict[str, Any],
) -> List[WorkflowStep]:
    """
    Build a workflow with 2-4 steps:
      - relax (optional)
      - static (SCF)
      - dos (NSCF from CHGCAR)
      - band (NSCF from CHGCAR)
    If SOC enabled: static is SOC-SCF; dos/band are SOC-NSCF.
    """
    steps: List[WorkflowStep] = []

    # Common blocks
    acc = base_accuracy_state(
        encut=common["encut"],
        prec=common["prec"],
        lreal=common["lreal"],
        addgrid=common["addgrid"],
        lasph=common["lasph"],
    )
    elec = electronic_relax_state(
        ediff=common["ediff"],
        nelm=common["nelm"],
        nelmin=common["nelmin"],
        ismear=common["ismear"],
        sigma=common["sigma"],
    )
    xc = xc_state(common.get("gga"))
    vdw = vdw_state(common["ivdw"])
    slab_corr = dipole_slab_state(idipol=common["idipol"], ldipol=True, dipol=common.get("dipol")) if system_kind == "slab" else IncarState()

    # 0) Relaxation (optional)
    if do_relax:
        relax = IncarState()
        relax.set("SYSTEM", f"{system_kind} relaxation", "Workflow step")
        relax.merge(acc)
        relax.merge(elec)
        relax.merge(xc)
        relax.merge(vdw)
        relax.merge(slab_corr)
        relax.merge(relaxation_state(isif=common["isif_relax"], ibrion=common["ibrion"], nsw=common["nsw"], ediffg=common["ediffg"], potim=common["potim"]))
        if common.get("pstress_kb") is not None:
            relax.merge(pressure_state(common["pstress_kb"]))
        # Magnetism in relax step: usually collinear; we allow if user wants
        if common["ispin"] == 2 and common.get("magmom_collinear"):
            relax.merge(magnetism_collinear_state(2, common["magmom_collinear"]))
        else:
            relax.merge(magnetism_collinear_state(1, None))
        relax.merge(io_state(lwave=True, lcharg=True, istart=0, icharg=2))
        steps.append(WorkflowStep("00_relax", relax, "Geometry relaxation"))

    # 1) Static SCF (always)
    static = IncarState()
    static.set("SYSTEM", f"{system_kind} static SCF" + (" + SOC" if do_soc else ""), "Workflow step")
    static.merge(acc)
    static.merge(elec)
    static.merge(xc)
    static.merge(vdw)
    static.merge(slab_corr)
    static.merge(static_state())
    static.merge(io_state(lwave=True, lcharg=True, istart=1 if do_relax else 0, icharg=2))

    if do_soc:
        static.merge(soc_noncollinear_state(
            saxis=common["saxis"],
            magmom_vec=common.get("magmom_soc"),
            isym=common["isym_soc"],
            gga_compat_false=True,
            lmaxmix=common.get("lmaxmix"),
        ))
        # In SOC, ISPIN is not used in the same way; keep it out to reduce confusion
        static.delete("ISPIN")
    else:
        static.merge(magnetism_collinear_state(common["ispin"], common.get("magmom_collinear")))

    steps.append(WorkflowStep("01_static", static, "Single-point SCF to generate WAVECAR/CHGCAR"))

    # 2) DOS (optional)
    if do_dos:
        dos = IncarState()
        dos.set("SYSTEM", f"{system_kind} DOS" + (" + SOC" if do_soc else ""), "Workflow step")
        dos.merge(acc)
        dos.merge(xc)
        dos.merge(vdw)
        dos.merge(slab_corr)
        dos.merge(static_state())
        # non-self-consistent from CHGCAR:
        dos.merge(io_state(lwave=False, lcharg=False, istart=1, icharg=11))
        # For DOS: recommend tetrahedron for insulators; for metals you might stay with smearing.
        # We'll still keep ISMEAR from common, but user can edit.
        dos.merge(electronic_relax_state(ediff=common["ediff_dos"], nelm=common["nelm"], nelmin=common["nelmin"], ismear=common["ismear_dos"], sigma=common["sigma_dos"]))
        dos.merge(dos_state(common["nedos"], common.get("emin"), common.get("emax"), lorbit=common["lorbit"]))
        if do_soc:
            dos.merge(soc_noncollinear_state(
                saxis=common["saxis"],
                magmom_vec=common.get("magmom_soc"),
                isym=common["isym_soc"],
                gga_compat_false=True,
                lmaxmix=common.get("lmaxmix"),
            ))
            dos.delete("ISPIN")
        else:
            dos.merge(magnetism_collinear_state(common["ispin"], common.get("magmom_collinear")))
        steps.append(WorkflowStep("02_dos", dos, "DOS from fixed charge density (needs CHGCAR from SCF)"))

    # 3) Band structure (optional)
    if do_band:
        band = IncarState()
        band.set("SYSTEM", f"{system_kind} band structure" + (" + SOC" if do_soc else ""), "Workflow step")
        band.merge(acc)
        band.merge(xc)
        band.merge(vdw)
        band.merge(slab_corr)
        band.merge(static_state())
        band.merge(io_state(lwave=False, lcharg=False, istart=1, icharg=11))
        # Band runs often use small smearing or tetrahedron depending on system; allow user values.
        band.merge(electronic_relax_state(ediff=common["ediff_band"], nelm=common["nelm"], nelmin=common["nelmin"], ismear=common["ismear_band"], sigma=common["sigma_band"]))
        band.merge(dos_state(common["nedos_band"], None, None, lorbit=common["lorbit"]))
        if do_soc:
            band.merge(soc_noncollinear_state(
                saxis=common["saxis"],
                magmom_vec=common.get("magmom_soc"),
                isym=common["isym_soc"],
                gga_compat_false=True,
                lmaxmix=common.get("lmaxmix"),
            ))
            band.delete("ISPIN")
        else:
            band.merge(magnetism_collinear_state(common["ispin"], common.get("magmom_collinear")))

        # Add a helpful reminder as a comment (not a tag): k-points path is in KPOINTS, not INCAR
        band.comments["ICHARG"] = "Non-SCF band run: provide a line-mode KPOINTS path; keep same POTCAR; needs CHGCAR from SCF."
        steps.append(WorkflowStep("03_band", band, "Band structure (needs line-mode KPOINTS)"))

    return steps


def write_workflow(steps: List[WorkflowStep], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for step in steps:
        d = out_dir / step.name
        d.mkdir(parents=True, exist_ok=True)
        write_incar_files(step.state, d / "INCAR")
        # also write a README-like note
        note = d / "README.txt"
        if not note.exists():
            note.write_text(step.description + "\n", encoding="utf-8")


# -----------------------------
# Tag Explorer (online/offline)
# -----------------------------

def infer_default_scalar(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    if " if " in s.lower() or " else " in s.lower():
        return None
    m = re.search(r"=\s*([^\s,;]+)", s)
    return m.group(1).strip() if m else None


def prompt_value_for_tag(info: WikiTagInfo) -> str:
    tag = info.incar_tag.upper()
    # Prefer built-in enums for some high-impact tags (wiki may list ranges like "ISMEAR > 0")
    prefer_enum = tag in {"ISMEAR", "SIGMA"} and tag in ENUM_OPTIONS
    # If we have an auto-detected option map (from wiki tables or options DB), offer it.
    if info.option_map:
        try:
            nopt = len(info.option_map)
        except Exception:
            nopt = 0
        if nopt > 0:
            default_pick = (nopt <= 30)
            if ask_yes_no(f"Pick {tag} from auto-detected options?", default_pick):
                val = choose_from_option_map(tag, info.option_map)
                if val.strip():
                    return val.strip()

    if tag in ENUM_OPTIONS:
        opts = [(label, value, helptext) for (label, value, helptext) in ENUM_OPTIONS[tag]]
        default_idx = 0
        dscalar = infer_default_scalar(info.default)
        if dscalar is not None:
            for i, (_, v, _) in enumerate(opts):
                if str(v).upper() == str(dscalar).upper():
                    default_idx = i
                    break

        picked = choose(f"Choose value for {tag}", opts, default_index=default_idx)

        # Handle special sentinel choices (custom entry)
        if str(picked) == "__MP_ORDER__":
            order = ask_int("Methfessel-Paxton order (>0)", 3, minv=1)
            return str(order)

        if str(picked) == "__CUSTOM_FLOAT__":
            # Try to infer a reasonable default from the wiki default, otherwise fall back
            default_float = 0.05
            if dscalar is not None:
                try:
                    default_float = float(str(dscalar).replace("D", "E").replace("d", "e"))
                except ValueError:
                    default_float = 0.05
            v = ask_float(f"Value for {tag} (eV)", default_float)
            return f"{v:g}"

        if str(picked) == "__CUSTOM_INT__":
            default_int = 0
            if dscalar is not None:
                try:
                    default_int = int(str(dscalar))
                except ValueError:
                    default_int = 0
            v = ask_int(f"Value for {tag}", default_int)
            return str(v)

        return str(picked)

    vtype = (info.vtype or "").strip().lower()
    dscalar = infer_default_scalar(info.default)

    if vtype in ("logical", "bool", "boolean"):
        default_bool = True
        if dscalar is not None and dscalar.upper() in (".FALSE.", "FALSE", "F"):
            default_bool = False
        yn = ask_yes_no(f"Set {tag} = .TRUE.?", default_bool)
        return ".TRUE." if yn else ".FALSE."

    if vtype in ("integer", "int"):
        default_int = 0
        if dscalar is not None:
            try:
                default_int = int(dscalar)
            except ValueError:
                default_int = 0
        v = ask_int(f"Value for {tag}", default_int)
        return str(v)

    if "real" in vtype or "float" in vtype or "double" in vtype:
        default_float = 0.0
        if dscalar is not None:
            try:
                default_float = float(dscalar.replace("D", "E").replace("d", "e"))
            except ValueError:
                default_float = 0.0
        v = ask_float(f"Value for {tag}", default_float)
        return f"{v:g}"

    suggested = dscalar or ""
    return ask(f"Value for {tag} (raw)", suggested)


def tag_explorer(state: IncarState, cache: Cache, online: bool, options_db: Optional[Dict[str, Any]] = None) -> None:
    if not cache.tags:
        print("No tag list in cache.")
        if online:
            print("Try: run --refresh-cache")
        return

    while True:
        print(hr("-"))
        print("Tag Explorer (search tags from VASP Wiki cache)")
        print("Commands: ':q' quit, ':ls' list current tags")
        q = ask("search", "")
        if q.strip().lower() in (":q", "q", "quit", "exit"):
            return
        if q.strip().lower() == ":ls":
            state.pretty_print()
            continue
        if not q.strip():
            continue

        key_u = q.strip().upper()
        matches: List[str] = []
        for title in cache.tags:
            incar_tag = incar_tag_from_page_title(title).upper()
            if key_u in incar_tag or key_u in title.upper():
                matches.append(title)

        if not matches:
            print("No matches.")
            continue

        matches = matches[:40]
        for i, t in enumerate(matches, start=1):
            print(f"{i:2d}) {incar_tag_from_page_title(t)}   (wiki: {t})")

        sel = ask("Select number to view (Enter cancels)", "")
        if sel.strip() == "":
            continue
        try:
            idx = int(sel) - 1
        except ValueError:
            print("Not a number.")
            continue
        if not (0 <= idx < len(matches)):
            print("Out of range.")
            continue

        title = matches[idx]
        info = get_tag_info(cache, title, online=online)
        # If offline or wiki page didn't yield options, try loading from options_db (if provided)
        if options_db and isinstance(options_db, dict):
            tdb = options_db.get('tags') if isinstance(options_db.get('tags'), dict) else options_db
            if isinstance(tdb, dict):
                ent = tdb.get(info.incar_tag)
                if isinstance(ent, dict) and ent.get('options') and not info.option_map:
                    info.option_map = ent.get('options')
                    info.option_map_sources = ent.get('sources')
                    info.option_map_confidence = ent.get('confidence')
        print(hr("="))
        print(f"Wiki page: {info.page_title}")
        print(f"INCAR tag: {info.incar_tag}")
        if info.vtype:
            print(f"Type:     {info.vtype}")
        if info.default:
            print(f"Default:  {info.default}")
        if info.description:
            print(f"Desc:     {info.description}")
        if info.url:
            print(f"URL:      {info.url}")

        # Show auto-detected Value→Meaning mapping summary
        if info.option_map:
            try:
                nopt = len(info.option_map)
            except Exception:
                nopt = 0
            if nopt:
                conf = info.option_map_confidence
                cstr = f"{conf:.2f}" if isinstance(conf, (int, float)) else "?"
                print(f"Option map: {nopt} values (confidence ~ {cstr})")

        # Show extracted tables (often contain option/value meaning)
        if info.tables:
            print("")
            print("Options / tables (from VASP Wiki):")
            for ti, tbl in enumerate(info.tables, start=1):
                # Ask how many rows to show if the table is large
                nrows = len(tbl)
                default_rows = 0  # default: show ALL rows; enter a smaller number to limit output
                show_rows = ask_int(f"  Table {ti}: rows to display (0 = all, max {nrows})", default_rows, minv=0, maxv=nrows)
                mr = nrows if show_rows == 0 else show_rows
                print("")
                print(f"[Table {ti}] showing {mr}/{nrows} rows")
                print(render_table_markdown(tbl, max_rows=mr))
                print("")
                if ti >= 3:
                    break

        # Show a readable excerpt of the page text (includes explanations)
        if info.text_excerpt:
            print("")
            print("Wiki page text excerpt:")
            print(info.text_excerpt)

        print(hr("="))

        if ask_yes_no(f"Add/set {info.incar_tag} in your INCAR?", False):
            raw = prompt_value_for_tag(info)
            if str(raw).strip() == "":
                print("Skipped.")
            else:
                state.set(info.incar_tag, str(raw).strip(), "Set via Tag Explorer (see VASP wiki)")
                print("Set.")


# -----------------------------
# AI assistant via OpenAI Responses API
# -----------------------------
# Official endpoint:
#   POST https://api.openai.com/v1/responses
# Auth:
#   Authorization: Bearer OPENAI_API_KEY
# Docs:
#   https://platform.openai.com/docs/api-reference/responses

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"

DEFAULT_AI_INSTRUCTIONS = """You are a senior computational materials scientist and VASP power user.
Help the user build correct, stable INCAR settings for VASP.
Focus on: relaxations, DOS, band structures, SOC/noncollinear magnetism, slabs, and dispersion corrections.

Rules:
- Be conservative and practical. Prefer robust defaults over exotic tweaks.
- If SOC/noncollinear: remind about ISYM, MAGMOM (3*NIONS), GGA_COMPAT, and vasp_ncl.
- If band/DOS NSCF: remind about ICHARG=11 and needing CHGCAR from a prior SCF run.
- If slabs: remind about LDIPOL/IDIPOL direction and sufficient vacuum.
- If variable cell (ISIF=3/7/8): remind about ENCUT/stress sensitivity and PSTRESS units (kB).

When proposing INCAR edits, include a patch block exactly like:

BEGIN_INCAR_PATCH
TAG = VALUE
TAG2 = VALUE2
END_INCAR_PATCH

Only include tags that should be added/changed. No commentary inside the patch block.
"""

@dataclass
class AiSession:
    enabled: bool = True
    model: str = "gpt-4.1"
    store: bool = True
    previous_response_id: Optional[str] = None
    instructions: str = DEFAULT_AI_INSTRUCTIONS


def _get_openai_api_key() -> Optional[str]:
    return os.environ.get("OPENAI_API_KEY")


def _http_post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: int = 90) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    for k, v in headers.items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def openai_responses_create(
    api_key: str,
    model: str,
    user_text: str,
    instructions: str,
    previous_response_id: Optional[str] = None,
    store: bool = True,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "input": user_text,
        "instructions": instructions,
        "store": bool(store),
    }
    if previous_response_id:
        payload["previous_response_id"] = previous_response_id

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": USER_AGENT,
    }

    # Optional org/project headers (if you use them)
    org = os.environ.get("OPENAI_ORGANIZATION") or os.environ.get("OPENAI_ORG_ID")
    proj = os.environ.get("OPENAI_PROJECT") or os.environ.get("OPENAI_PROJECT_ID")
    if org:
        headers["OpenAI-Organization"] = org
    if proj:
        headers["OpenAI-Project"] = proj

    return _http_post_json(OPENAI_RESPONSES_URL, payload, headers=headers)


def extract_output_text(resp: Dict[str, Any]) -> str:
    parts: List[str] = []
    for item in resp.get("output", []) or []:
        if isinstance(item, dict) and item.get("type") == "message":
            for c in item.get("content", []) or []:
                if isinstance(c, dict) and c.get("type") == "output_text" and "text" in c:
                    parts.append(str(c.get("text", "")))
    return "\n".join([p for p in parts if p.strip()]).strip()


_PATCH_RE = re.compile(r"BEGIN_INCAR_PATCH\s*(.*?)\s*END_INCAR_PATCH", re.IGNORECASE | re.DOTALL)


def extract_incar_patch(text: str) -> Dict[str, str]:
    m = _PATCH_RE.search(text)
    if not m:
        return {}
    block = m.group(1)
    out: Dict[str, str] = {}
    for ln in block.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or ln.startswith("!"):
            continue
        if "=" not in ln:
            continue
        tag, val = ln.split("=", 1)
        tag = tag.strip().upper()
        val = val.strip()
        if tag:
            out[tag] = val
    return out


def ai_assistant_flow(state: IncarState, ai: AiSession) -> None:
    print(hr("="))
    print("AI assistant (OpenAI API) — ask VASP/INCAR questions")
    print(hr("="))

    api_key = _get_openai_api_key()
    if not api_key:
        print("OPENAI_API_KEY is not set.")
        print("Set it in your shell, e.g.:")
        print("  export OPENAI_API_KEY='...your key...'")
        print("Security: do NOT hardcode keys in the script.")
        return

    while True:
        print("")
        print("AI menu:")
        print(f"  1) Ask a question (model: {ai.model})")
        print(f"  2) Change model (current: {ai.model})")
        print(f"  3) Toggle conversation memory/store (current: {'ON' if ai.store else 'OFF'})")
        print("  4) Reset AI conversation state")
        print("  5) Back")
        ch = ask("Choose", "1").strip()

        if ch == "1":
            q = ask("Your question", "")
            if not q.strip():
                continue
            incar_text = "\n".join([f"{k} = {state.tags[k]}" for k in sorted(state.tags.keys())]) or "(no INCAR tags yet)"

            user_text = (
                "User question:\n"
                f"{q}\n\n"
                "Current INCAR draft (TAG = VALUE):\n"
                f"{incar_text}\n"
            )

            try:
                resp = openai_responses_create(
                    api_key=api_key,
                    model=ai.model,
                    user_text=user_text,
                    instructions=ai.instructions,
                    previous_response_id=(ai.previous_response_id if ai.store else None),
                    store=ai.store,
                )
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                print(hr("-"))
                print(f"OpenAI API error (HTTP {e.code}): {e.reason}")
                if body:
                    print(body[:2000])
                print(hr("-"))
                continue
            except Exception as e:
                print(f"OpenAI API error: {e}")
                continue

            ai.previous_response_id = resp.get("id") if ai.store else None
            answer = extract_output_text(resp)
            if not answer:
                print("(No text output found.)")
                continue

            print(hr("-"))
            print(answer)
            print(hr("-"))

            patch = extract_incar_patch(answer)
            if patch:
                print("Detected INCAR patch:")
                for k, v in patch.items():
                    print(f"  {k} = {v}")
                if ask_yes_no("Apply these changes to the current INCAR?", True):
                    for k, v in patch.items():
                        state.set(k, v, "Suggested by AI assistant")
                    print("Applied.")

        elif ch == "2":
            m = ask("Model ID", ai.model)
            if m.strip():
                ai.model = m.strip()
        elif ch == "3":
            ai.store = not ai.store
            if not ai.store:
                ai.previous_response_id = None
        elif ch == "4":
            ai.previous_response_id = None
        elif ch == "5":
            return
        else:
            print("Unknown selection.")


# -----------------------------
# Interactive presets / workflow wizard
# -----------------------------

def prompt_common_settings(system_kind: str) -> Dict[str, Any]:
    """
    Ask the user for settings used across steps and return a dict.
    """
    print(hr("="))
    print("Common settings for the workflow")
    print(hr("="))

    # POTCAR-based ENCUT suggestion
    potcar_path = ask("Path to POTCAR for ENMAX (optional)", "POTCAR")
    enmax = parse_potcar_enmax(Path(potcar_path))
    if enmax is not None:
        print(f"  Found max(ENMAX) ≈ {enmax:g} eV in POTCAR.")
    else:
        print("  Could not parse ENMAX from POTCAR (or file missing).")

    isif_relax = 2
    pstress_kb = None

    if system_kind == "bulk":
        isif_relax = choose(
            "Bulk relaxation: what to relax (ISIF)?",
            [(lbl, int(val), helptext) for (lbl, val, helptext) in ENUM_OPTIONS["ISIF"]],
            default_index=1,  # suggest ISIF=3 for bulk
        )
        if isif_relax in (3, 7, 8, 6):
            # external pressure makes sense mostly for variable-cell
            if ask_yes_no("Apply external pressure PSTRESS?", False):
                pval = ask_float("Pressure value", 0.0)
                unit = choose(
                    "Pressure unit (PSTRESS uses kB/kBar internally)",
                    [
                        ("kB (kBar)", "kB", "VASP PSTRESS unit"),
                        ("GPa", "GPa", "1 GPa = 10 kB"),
                    ],
                    default_index=1,
                )
                pstress_kb = convert_pressure_to_kb(pval, unit)
                print(f"  PSTRESS will be set to {pstress_kb:g} kB.")
    else:
        print("Slab/surface: usually keep the cell fixed and relax ions only (ISIF=2).")
        isif_relax = 2

    # ENCUT suggestion
    relax_cell = (system_kind == "bulk" and isif_relax in (3, 6, 7, 8))
    factor = 1.30 if relax_cell else 1.00
    if enmax is not None:
        suggested = int(math.ceil(enmax * factor))
        encut = ask_int(f"ENCUT (suggested ceil({factor:.2f}×ENMAX)={suggested})", suggested, minv=200)
    else:
        encut = ask_int("ENCUT (eV)", 520, minv=200)

    prec = choose(
        "PREC",
        [(lbl, val, helptext) for (lbl, val, helptext) in ENUM_OPTIONS["PREC"]],
        default_index=2 if relax_cell else 1,
    )
    lreal = choose(
        "LREAL",
        [(lbl, val, helptext) for (lbl, val, helptext) in ENUM_OPTIONS["LREAL"]],
        default_index=0,
    )
    addgrid = ask_yes_no("ADDGRID = .TRUE.? (often improves force smoothness)", True)
    lasph = ask_yes_no("LASPH = .TRUE.? (recommended for many systems)", True)

    # Smearing
    metal = choose(
        "System type for occupations",
        [
            ("Metal", True, "ISMEAR=1 (relax), SIGMA≈0.2"),
            ("Insulator/semiconductor", False, "ISMEAR=0, SIGMA≈0.05"),
        ],
        default_index=0,
    )
    if metal:
        ismear = ask_int("ISMEAR (relax default 1)", 1)
        sigma = ask_float("SIGMA (eV)", 0.2)
    else:
        ismear = ask_int("ISMEAR (relax default 0)", 0)
        sigma = ask_float("SIGMA (eV)", 0.05)

    # DOS/Band smearing
    print("\nDOS / band settings (for NSCF runs)")
    ismear_dos = choose(
        "ISMEAR for DOS",
        [(lbl, int(val), helptext) for (lbl, val, helptext) in ENUM_OPTIONS["ISMEAR"] if str(val).lstrip("+-").isdigit()],
        default_index=3 if not metal else 2,
    )
    sigma_dos = ask_float("SIGMA for DOS (if used)", 0.05 if not metal else 0.2)

    ismear_band = choose(
        "ISMEAR for band structure",
        [(lbl, int(val), helptext) for (lbl, val, helptext) in ENUM_OPTIONS["ISMEAR"] if str(val).lstrip("+-").isdigit()],
        default_index=0 if metal else 3,
    )
    sigma_band = ask_float("SIGMA for band (if used)", 0.05 if not metal else 0.2)

    # Convergence
    ediff = ask_float("EDIFF (eV)", 1e-6)
    ediff_dos = ask_float("EDIFF for DOS NSCF (eV)", 1e-6)
    ediff_band = ask_float("EDIFF for band NSCF (eV)", 1e-6)
    nelm = ask_int("NELM", 90)
    nelmin = ask_int("NELMIN", 6)

    # Ionic relax
    ibrion = choose(
        "IBRION",
        [(lbl, int(val), helptext) for (lbl, val, helptext) in ENUM_OPTIONS["IBRION"]],
        default_index=0,
    )
    potim = ask_float("POTIM (only for relax; typical 0.5)", 0.5)
    nsw = ask_int("NSW", 100)
    ediffg = ask_float("EDIFFG (negative -> force; eV/Å)", -0.02)

    # XC functional selector
    gga = choose(
        "GGA functional (optional)",
        [
            ("PBE (GGA=PE)", "PE", ""),
            ("PBEsol (GGA=PS)", "PS", ""),
            ("Skip (don't write GGA tag)", "", ""),
        ],
        default_index=0,
    )
    if gga == "":
        gga = None

    # vdW
    ivdw = choose(
        "Dispersion correction (IVDW)",
        [(lbl, int(val), helptext) for (lbl, val, helptext) in ENUM_OPTIONS["IVDW"]],
        default_index=0,
    )

    # slab dipole correction
    idipol = 3
    dipol = None
    if system_kind == "slab":
        print("\nSlab electrostatic correction")
        idipol = ask_int("IDIPOL direction (1/2/3) (usually vacuum along 3)", 3, minv=1, maxv=3)
        if ask_yes_no("Specify DIPOL center explicitly?", False):
            dipol = ask("DIPOL (x y z in Å or fractional, per VASP)", "")

    # Magnetism / SOC
    print("\nMagnetism / SOC")
    do_soc = ask_yes_no("Enable SOC (LSORBIT)?", False)

    ispin = 1
    magmom_col = None
    saxis = "0 0 1"
    magmom_soc = None
    isym_soc = -1
    lmaxmix = None

    if do_soc:
        saxis = ask("SAXIS", "0 0 1")
        isym_soc = ask_int("ISYM for SOC (recommend -1)", -1)
        # LMAXMIX suggestion
        if ask_yes_no("Set LMAXMIX (recommended if d/f or +U)?", True):
            lmaxmix = ask_int("LMAXMIX (4 for d, 6 for f)", 4)
        # MAGMOM vector helper
        poscar_path = ask("Path to POSCAR to get NIONS (optional)", "POSCAR")
        nions = None
        try:
            _, _, nions = parse_poscar_symbols_counts_nions(Path(poscar_path))
        except Exception:
            nions = None

        if nions is not None:
            print(f"Detected NIONS = {nions}. SOC MAGMOM needs 3*NIONS values.")
            mode = choose(
                "MAGMOM helper",
                [
                    ("Uniform along +z (0 0 m for each atom)", "uniformz", ""),
                    ("Enter manually (3*NIONS)", "manual", ""),
                    ("Skip", "skip", ""),
                ],
                default_index=0,
            )
            if mode == "uniformz":
                m = ask_float("Moment magnitude (µB)", 1.0)
                parts: List[str] = []
                for _ in range(nions):
                    parts.extend(["0", "0", f"{m:g}"])
                magmom_soc = " ".join(parts)
            elif mode == "manual":
                magmom_soc = ask("MAGMOM (raw 3*NIONS)", "")
        else:
            print("Could not read NIONS. You'll need to set MAGMOM manually for SOC if magnetic.")
            magmom_soc = ask("MAGMOM (raw 3*NIONS) (optional)", "")

    else:
        ispin = choose("Collinear magnetism?", [("No (ISPIN=1)", 1, ""), ("Yes (ISPIN=2)", 2, "Requires MAGMOM")], default_index=0)
        if ispin == 2:
            magmom_col = ask("MAGMOM (collinear, NIONS values or compressed form)", "")

    # DOS params
    nedos = ask_int("NEDOS (DOS points)", 2000)
    emin = ask_float("EMIN (eV) (enter large range like -10)", -10.0)
    emax = ask_float("EMAX (eV) (enter like +10)", 10.0)
    lorbit = ask_int("LORBIT (11 common for projected DOS/PROCAR)", 11)

    # Band: sometimes you don't need huge NEDOS; but keep separate for completeness
    nedos_band = ask_int("NEDOS used for band output grids (ok to keep 2000)", 2000)

    return {
        "encut": encut,
        "prec": prec,
        "lreal": lreal,
        "addgrid": addgrid,
        "lasph": lasph,
        "ediff": ediff,
        "ediff_dos": ediff_dos,
        "ediff_band": ediff_band,
        "nelm": nelm,
        "nelmin": nelmin,
        "ismear": ismear,
        "sigma": sigma,
        "ismear_dos": ismear_dos,
        "sigma_dos": sigma_dos,
        "ismear_band": ismear_band,
        "sigma_band": sigma_band,
        "ibrion": ibrion,
        "potim": potim,
        "nsw": nsw,
        "ediffg": ediffg,
        "gga": gga,
        "ivdw": ivdw,
        "isif_relax": isif_relax,
        "pstress_kb": pstress_kb,
        "idipol": idipol,
        "dipol": dipol,
        "do_soc": do_soc,
        "ispin": ispin,
        "magmom_collinear": magmom_col,
        "saxis": saxis,
        "magmom_soc": magmom_soc,
        "isym_soc": isym_soc,
        "lmaxmix": lmaxmix,
        "nedos": nedos,
        "emin": emin,
        "emax": emax,
        "lorbit": lorbit,
        "nedos_band": nedos_band,
    }


def workflow_wizard() -> None:
    system_kind = choose(
        "System kind",
        [("Bulk (3D periodic)", "bulk", ""), ("Surface/slab", "slab", "Will enable dipole correction options")],
        default_index=0,
    )

    do_relax = ask_yes_no("Include geometry relaxation step?", True)
    do_dos = ask_yes_no("Include DOS step (NSCF from CHGCAR)?", True)
    do_band = ask_yes_no("Include band structure step (NSCF from CHGCAR)?", True)

    common = prompt_common_settings(system_kind)
    do_soc = bool(common["do_soc"])

    # For slabs, we almost always recommend at least static and then DOS/band
    steps = build_workflow_steps(
        system_kind=system_kind,
        do_relax=do_relax,
        do_soc=do_soc,
        do_dos=do_dos,
        do_band=do_band,
        common=common,
    )

    print(hr("-"))
    print("Workflow steps to be written:")
    for st in steps:
        print(f"  {st.name}: {st.description}")
    print(hr("-"))

    outdir = ask("Output directory for workflow", "vasp_workflow")
    outp = Path(outdir)
    write_workflow(steps, outp)
    print(f"Workflow written to: {outp.resolve()}")
    print("Tip: Copy POSCAR/POTCAR/KPOINTS into each step folder as needed.")
    if do_band:
        print("Band step needs a LINE-mode KPOINTS path (separate file).")



# -----------------------------
# Single INCAR wizard: structure optimization
# -----------------------------

def wizard_structure_optimization(state: IncarState, cache: Cache, online: bool) -> None:
    print(hr("="))
    print("Structure optimization wizard (INCAR)")
    print(hr("="))
    print("Tip: you can always edit or add extra tags later using the Tag Explorer.\n")

    system = ask("SYSTEM", "Structure optimization")
    state.set("SYSTEM", system, "Label printed in OUTCAR")

    # degrees of freedom via ISIF
    isif = choose(
        "What do you want to relax (ISIF)?",
        [
            ("Ions only (fixed cell)", 2, "ISIF=2"),
            ("Ions + cell shape + volume (full variable cell)", 3, "ISIF=3 (more sensitive to Pulay stress)"),
            ("Ions + cell shape (fixed volume)", 4, "ISIF=4"),
            ("Volume only (no ions, no shape)", 7, "ISIF=7"),
        ],
        default_index=0,
    )
    state.set("ISIF", str(isif), "Relax degrees of freedom")

    # Optional external pressure (PSTRESS) for variable-cell / volume relaxations
    # Units: VASP expects kB (kBar). 1 GPa = 10 kB.
    if isif in (3, 7):
        if ask_yes_no("Apply external pressure PSTRESS?", False):
            pval = ask_float("Pressure value", 0.0)
            unit = choose(
                "Pressure unit (PSTRESS uses kB/kBar internally)",
                [
                    ("kB (kBar)", "kB", "VASP PSTRESS unit"),
                    ("GPa", "GPa", "1 GPa = 10 kB"),
                ],
                default_index=1,
            )
            try:
                pstress_kb = convert_pressure_to_kb(pval, unit)
                state.set("PSTRESS", f"{pstress_kb:g}", "External pressure (kB/kBar)")
                print(f"  PSTRESS will be set to {pstress_kb:g} kB.")
            except Exception as e:
                print(f"  Could not set PSTRESS: {e}")


    # ionic algorithm
    ibrion = choose(
        "Choose ionic optimizer (IBRION)",
        [
            ("Conjugate-gradient (robust)", 2, "IBRION=2"),
            ("RMM-DIIS (often good near minimum)", 1, "IBRION=1"),
            ("Damped MD (useful if far from minimum)", 3, "IBRION=3"),
        ],
        default_index=0,
    )
    state.set("IBRION", str(ibrion), "Ionic relaxation algorithm")

    nsw = ask_int("NSW (max ionic steps)", 100, minv=0)
    state.set("NSW", str(nsw), "Max ionic steps")

    ediffg = ask_float("EDIFFG (negative => force criterion, eV/Å)", -0.02)
    state.set("EDIFFG", f"{ediffg:g}", "Ionic stopping condition (forces if negative)")

    # electronic convergence
    ediff = ask_float("EDIFF (electronic convergence, eV)", 1e-6)
    state.set("EDIFF", f"{ediff:.1e}".replace("e", "E"), "SCF stopping condition")

    nelm = ask_int("NELM (max SCF steps)", 90, minv=1)
    state.set("NELM", str(nelm), "Max SCF iterations")
    nelmin = ask_int("NELMIN (min SCF steps)", 6, minv=0)
    state.set("NELMIN", str(nelmin), "Min SCF iterations")

    # ENCUT (optional auto from POTCAR)
    print("\nENCUT setup")
    potcar_path = ask("Path to POTCAR (optional; used to suggest ENCUT from ENMAX)", "POTCAR")
    potcar = Path(potcar_path)
    enmax = parse_potcar_enmax(potcar) if potcar.exists() else None
    relax_cell = isif in (3, 6, 7, 8)
    factor = 1.30 if relax_cell else 1.00

    if enmax is not None:
        suggested = int(math.ceil(enmax * factor))
        print(f"  Found max(ENMAX) ~ {enmax:g} eV in POTCAR.")
        if relax_cell:
            print("  Cell/volume relaxation selected -> recommending higher ENCUT to reduce Pulay stress.")
        encut = ask_int("ENCUT (eV)", suggested, minv=100)
        state.set("ENCUT", str(encut), f"Suggested from POTCAR: ceil({factor:.2f}×max(ENMAX))")
    else:
        encut = ask_int("ENCUT (eV) (POTCAR ENMAX not found)", 520, minv=100)
        state.set("ENCUT", str(encut), "Set manually (POTCAR ENMAX unavailable)")

    # precision / grids
    prec = choose(
        "PREC (precision)",
        [
            ("Accurate (good default for relax)", "Accurate", "Recommended for reliable forces"),
            ("High (useful for sensitive stress/cell relax)", "High", "More expensive; can help stress"),
            ("Normal (faster; less reliable forces)", "Normal", "Use cautiously"),
        ],
        default_index=0 if not relax_cell else 1,
    )
    state.set("PREC", prec, "FFT/grid precision")

    lreal = choose(
        "LREAL (projection operators)",
        [
            ("Auto (good for large systems)", "Auto", "VASP decides for speed"),
            ("False (more accurate)", ".FALSE.", "Recommended for small/medium cells"),
            ("True (forces real-space projection)", ".TRUE.", "Rarely recommended"),
        ],
        default_index=0,
    )
    state.set("LREAL", lreal, "Projection operators mode")

    addgrid = ask_yes_no("Use ADDGRID? (often helps force smoothness)", True)
    state.set("ADDGRID", ".TRUE." if addgrid else ".FALSE.", "Additional support grid")

    lasph = ask_yes_no("Use LASPH? (recommended for aspherical densities)", True)
    state.set("LASPH", ".TRUE." if lasph else ".FALSE.", "Non-spherical PAW corrections")

    # smearing / metal
    print("\nOccupations / smearing")
    occ = choose(
        "Is your system metallic?",
        [
            ("Insulator / semiconductor", "insulator", "ISMEAR=0, SIGMA~0.05"),
            ("Metal", "metal", "ISMEAR=1, SIGMA~0.2"),
            ("Not sure / default", "unknown", "Use safe defaults (0, 0.05)"),
        ],
        default_index=2,
    )
    if occ == "metal":
        state.set("ISMEAR", "1", "Methfessel-Paxton (metals)")
        sigma = ask_float("SIGMA (eV)", 0.2)
        state.set("SIGMA", f"{sigma:g}", "Smearing width")
    else:
        state.set("ISMEAR", "0", "Gaussian smearing (safe default)")
        sigma = ask_float("SIGMA (eV)", 0.05)
        state.set("SIGMA", f"{sigma:g}", "Smearing width")

    # XC functional (keep simple)
    print("\nExchange-correlation")
    xc = choose(
        "Select GGA functional (GGA tag)",
        [
            ("PBE", "PE", "GGA=PE"),
            ("PBEsol", "PS", "GGA=PS"),
            ("RPBE", "RP", "GGA=RP"),
            ("revPBE", "RE", "GGA=RE"),
            ("Skip (set later)", "", "Do not write GGA"),
        ],
        default_index=0,
    )
    if xc:
        state.set("GGA", xc, "GGA functional selector")

    # vdW correction
    print("\nDispersion correction (vdW)")
    vdw = choose(
        "Choose dispersion correction (IVDW)",
        [
            ("None", 0, "No vdW correction"),
            ("DFT-D3 (zero damping)", 11, "IVDW=11"),
            ("DFT-D3 (BJ damping)", 12, "IVDW=12"),
        ],
        default_index=0,
    )
    if vdw != 0:
        state.set("IVDW", str(vdw), "vdW dispersion correction")

    # Magnetism / SOC
    print("\nMagnetism / SOC")
    spin = choose(
        "Choose spin treatment",
        [
            ("Non-spin-polarized (non-magnetic)", "nonmag", "ISPIN=1"),
            ("Collinear spin-polarized", "collinear", "ISPIN=2 + MAGMOM"),
            ("SOC (spin-orbit coupling)", "soc", "LSORBIT=.TRUE. (requires vasp_ncl)"),
        ],
        default_index=0,
    )

    if spin == "nonmag":
        state.set("ISPIN", "1", "Non-spin-polarized")
    elif spin == "collinear":
        state.set("ISPIN", "2", "Spin-polarized (collinear)")
        # simple MAGMOM helper
        poscar_path = ask("Path to POSCAR (optional, for NIONS)", "POSCAR")
        nions = None
        try:
            symbols, counts, nions = parse_poscar_symbols_counts_nions(Path(poscar_path))
        except Exception:
            nions = None

        if nions is not None:
            print(f"  Detected NIONS = {nions}.")
            mode = choose(
                "MAGMOM helper",
                [
                    ("Uniform moment for all atoms", "uniform", "MAGMOM = m m m ..."),
                    ("Enter MAGMOM manually", "manual", "You provide the full MAGMOM line"),
                    ("Skip for now", "skip", ""),
                ],
                default_index=0,
            )
            if mode == "uniform":
                m = ask_float("Uniform moment (µB)", 1.0)
                state.set("MAGMOM", " ".join([f"{m:g}"] * nions), "Uniform initial moments")
            elif mode == "manual":
                mm = ask("MAGMOM (raw)", "")
                if mm.strip():
                    state.set("MAGMOM", mm.strip(), "User-supplied MAGMOM")
        else:
            print("  Could not parse POSCAR. If magnetic, set MAGMOM manually later.")
    elif spin == "soc":
        # SOC implies noncollinear spinors; keep the setup conservative
        state.set("LSORBIT", ".TRUE.", "Activate SOC (requires vasp_ncl)")
        state.set("LNONCOLLINEAR", ".TRUE.", "Noncollinear (implied by SOC)")
        saxis = ask("SAXIS (3 numbers)", "0 0 1")
        state.set("SAXIS", saxis, "Spin quantization axis")

        # symmetry and GGA_COMPAT for SOC
        isym = ask_int("ISYM (recommend -1 for SOC)", -1)
        state.set("ISYM", str(isym), "Symmetry handling (often -1 for SOC)")

        gga_compat = ask_yes_no("Set GGA_COMPAT = .FALSE.? (recommended for noncollinear/SOC)", True)
        state.set("GGA_COMPAT", ".FALSE." if gga_compat else ".TRUE.", "GGA cutoff behavior")

        # MAGMOM (vector per atom) helper
        poscar_path = ask("Path to POSCAR (optional, for NIONS)", "POSCAR")
        nions = None
        try:
            symbols, counts, nions = parse_poscar_symbols_counts_nions(Path(poscar_path))
        except Exception:
            nions = None

        if nions is not None:
            print(f"  Detected NIONS = {nions}. SOC/noncollinear MAGMOM needs 3*NIONS values.")
            mode = choose(
                "MAGMOM helper (SOC/noncollinear)",
                [
                    ("Uniform moment along +SAXIS (0 0 m for each atom)", "uniformz", "Builds 3*NIONS components"),
                    ("Enter MAGMOM manually (3*NIONS)", "manual", "You provide the full vector list"),
                    ("Skip for now", "skip", ""),
                ],
                default_index=0,
            )
            if mode == "uniformz":
                m = ask_float("Moment magnitude (µB)", 1.0)
                parts: List[str] = []
                for _ in range(nions):
                    parts.extend(["0", "0", f"{m:g}"])
                state.set("MAGMOM", " ".join(parts), "Uniform vector moments (0 0 m)")
            elif mode == "manual":
                mm = ask("MAGMOM (raw 3*NIONS)", "")
                if mm.strip():
                    state.set("MAGMOM", mm.strip(), "User-supplied MAGMOM vector list")
        else:
            print("  Could not parse POSCAR. If magnetic/SOC, set MAGMOM manually later.")

        # Optional LMAXMIX (common tweak for d/f systems)
        if ask_yes_no("Set LMAXMIX? (often 4 for d, 6 for f)", True):
            lmx = choose(
                "Choose LMAXMIX",
                [
                    ("4 (d elements)", 4, ""),
                    ("6 (f elements)", 6, ""),
                    ("Other", -1, ""),
                ],
                default_index=0,
            )
            if lmx == -1:
                lmx = ask_int("LMAXMIX", 4, minv=0)
            state.set("LMAXMIX", str(lmx), "Mixer angular momentum")

        # VOSKOWN (rare)
        if ask_yes_no("Set VOSKOWN=1? (usually irrelevant for PBE/PBEsol)", False):
            state.set("VOSKOWN", "1", "Vosko-Wilk-Nusair interpolation")

    # restart / outputs
    print("\nI/O / restarts")
    istart = ask_int("ISTART (0 fresh, 1 restart from WAVECAR)", 0, minv=0, maxv=1)
    state.set("ISTART", str(istart), "Restart mode")

    lwave = ask_yes_no("Write WAVECAR (LWAVE)?", True)
    state.set("LWAVE", ".TRUE." if lwave else ".FALSE.", "Write wavefunctions")

    lcharg = ask_yes_no("Write CHGCAR (LCHARG)?", True)
    state.set("LCHARG", ".TRUE." if lcharg else ".FALSE.", "Write charge density")

    print("\nWizard finished. Current INCAR tags:")
    print(hr("-"))
    state.pretty_print()
    print(hr("-"))
    print("Next: you can (1) add extra tags via Tag Explorer, or (2) write INCAR.\n")


# -----------------------------
# Tag explorer / editor
# -----------------------------

# -----------------------------
# Main menu
# -----------------------------

# -----------------------------
# Project workflow wizard (bulk/slab/pressure series)
# -----------------------------

def _parse_float_list(s: str) -> List[float]:
    """
    Parse a whitespace/comma-separated list of floats.
    Accepts e.g. "0 2 4" or "0,2,4" or "0 2.5 4".
    """
    s = (s or "").strip()
    if not s:
        return []
    parts = re.split(r"[,\s]+", s.strip())
    out: List[float] = []
    for p in parts:
        if not p:
            continue
        try:
            out.append(float(p))
        except ValueError:
            raise ValueError(f"Cannot parse number: {p!r}")
    return out


def _pressure_dir_label_gpa(p: float) -> str:
    """
    Convert pressure in GPa to a folder label like:
      0   -> P0
      2   -> P2
      2.5 -> P2p5
     -1  -> Pm1
    """
    # avoid ugly floats in folder names
    if abs(p - round(p)) < 1e-8:
        ip = int(round(p))
        return f"P{ip}" if ip >= 0 else f"Pm{abs(ip)}"
    # keep one decimal if needed
    s = f"{p:.3f}".rstrip("0").rstrip(".")
    s = s.replace("-", "m").replace(".", "p")
    return f"P{s}"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_kpoints_mesh(
    path: Path,
    nk: Tuple[int, int, int],
    shift: Tuple[int, int, int] = (0, 0, 0),
    title: str = "Automatic mesh",
    scheme: str = "Monkhorst-Pack",
) -> None:
    """Write a simple automatic mesh KPOINTS file.

    Parameters
    ----------
    scheme
        Either "Monkhorst-Pack" (default) or "Gamma" for Γ-centered meshes.
        Γ-centered meshes are recommended for tetrahedron occupations (ISMEAR = -4/-5/-14/-15).
    """
    sch = (scheme or "Monkhorst-Pack").strip()
    if sch.lower() in ("gamma", "g", "gamma-centered", "gamma_centered"):
        sch = "Gamma"
    elif sch.lower() in ("monkhorst", "monkhorst-pack", "mp", "m"):
        sch = "Monkhorst-Pack"
    _write_text(
        path,
        "\n".join(
            [
                title,
                "0",
                sch,
                f"{nk[0]} {nk[1]} {nk[2]}",
                f"{shift[0]} {shift[1]} {shift[2]}",
                "",
            ]
        ),
    )




def write_kpoints_band_placeholder(path: Path, system_kind: str) -> None:
    """
    Write a *placeholder* line-mode KPOINTS file. Intended to be replaced by VASPKIT or user-provided k-path.
    We keep it syntactically valid so VASP won't choke if accidentally run, but it is NOT a real high-symmetry path.
    """
    if system_kind == "slab":
        # simple 2D-ish path placeholder: Gamma -> M -> K -> Gamma in fractional reciprocal coords (hex-ish)
        body = [
            "KPOINTS placeholder (REPLACE with VASPKIT k-path for slab/surface)",
            "20",
            "Line-mode",
            "reciprocal",
            "0.0 0.0 0.0 1  ! Γ",
            "0.5 0.0 0.0 1  ! M (placeholder)",
            "",
            "0.5 0.0 0.0 1  ! M",
            "0.333333 0.333333 0.0 1  ! K (placeholder)",
            "",
            "0.333333 0.333333 0.0 1  ! K",
            "0.0 0.0 0.0 1  ! Γ",
            "",
        ]
    else:
        body = [
            "KPOINTS placeholder (REPLACE with VASPKIT/Seekpath k-path for bulk)",
            "20",
            "Line-mode",
            "reciprocal",
            "0.0 0.0 0.0 1  ! Γ",
            "0.5 0.0 0.0 1  ! X (placeholder)",
            "",
            "0.5 0.0 0.0 1  ! X",
            "0.5 0.5 0.0 1  ! M (placeholder)",
            "",
            "0.5 0.5 0.0 1  ! M",
            "0.0 0.0 0.0 1  ! Γ",
            "",
        ]
    _write_text(path, "\n".join(body))


def write_wannier90_win(
    path: Path,
    num_wann: int,
    projections: str,
    dis_win: str = "-8 8",
    dis_froz: str = "-2 2",
) -> None:
    """Write a minimal wannier90.win suitable for VASP AMN/MMN generation and postw90."""
    try:
        dis_min, dis_max = [float(x) for x in dis_win.split()[:2]]
    except Exception:
        dis_min, dis_max = -8.0, 8.0
    try:
        froz_min, froz_max = [float(x) for x in dis_froz.split()[:2]]
    except Exception:
        froz_min, froz_max = -2.0, 2.0

    proj_lines = [p.strip() for p in (projections or "").replace(",", ";").split(";") if p.strip()]
    if not proj_lines:
        proj_lines = ["random"]

    lines = [
        f"num_wann = {int(num_wann)}",
        f"dis_win_min = {dis_min:g}",
        f"dis_win_max = {dis_max:g}",
        f"dis_froz_min = {froz_min:g}",
        f"dis_froz_max = {froz_max:g}",
        "",
        "begin projections",
        *proj_lines,
        "end projections",
        "",
        "bands_plot = true",
        "dos = true",
        "",
    ]
    _write_text(path, "\n".join(lines))


def write_wannier90_runner(step_dir: Path, wannier90_exe: str = "wannier90.x", postw90_exe: str = "postw90.x") -> None:
    """Write a small runner for wannier90/postw90 after the VASP Wannier interface step."""
    script = f"""#!/usr/bin/env bash
set -e
set -o pipefail

if [ -f /home/shahi/bin/dft_tools/core_affinity.sh ]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi

WANNIER90_EXE="${{WANNIER90_EXE:-{wannier90_exe}}}"
POSTW90_EXE="${{POSTW90_EXE:-{postw90_exe}}}"

if command -v "$WANNIER90_EXE" >/dev/null 2>&1; then
  WANNIER90_EXE="$(command -v "$WANNIER90_EXE")"
elif [ ! -x "$WANNIER90_EXE" ]; then
  echo "ERROR: wannier90.x not found. Set WANNIER90_EXE=/path/to/wannier90.x"
  exit 1
fi

"$WANNIER90_EXE" wannier90 2>&1 | tee wannier90.run.log

if [ -n "${{POSTW90_CMD:-}}" ]; then
  bash -lc "$POSTW90_CMD wannier90" 2>&1 | tee postw90.run.log
  exit 0
fi

if command -v "$POSTW90_EXE" >/dev/null 2>&1; then
  POSTW90_EXE="$(command -v "$POSTW90_EXE")"
elif [ ! -x "$POSTW90_EXE" ]; then
  echo "postw90.x not found; skipping postw90 DOS/band interpolation."
  exit 0
fi

"$POSTW90_EXE" wannier90 2>&1 | tee postw90.run.log
"""
    p = step_dir / "run_wannier90.sh"
    _write_text(p, script)
    _make_executable(p)


def _copy_if_exists(src: Optional[Path], dst: Path) -> None:
    if not src:
        return
    try:
        if src.exists() and src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    except Exception:
        # non-fatal
        pass


def _make_executable(path: Path) -> None:
    try:
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except Exception:
        pass


def write_step_run_script(step_dir: Path, soc: bool) -> None:
    """
    Write a small run.sh that uses environment variables:

      - NPROCS   : number of MPI ranks (default: 8)
      - VASP_STD : path to the non-SOC binary (default: vasp_std)
      - VASP_NCL : path to the SOC/noncollinear binary (default: vasp_ncl)

    The run is always logged with:
        mpirun ... 2>&1 | tee vasp.out
    """
    if soc:
        # Do NOT silently fall back to vasp_std: many installations require vasp_ncl for SOC.
        exe_hint = "${VASP_NCL:-vasp_ncl}"
        err_msg = "ERROR: SOC step requires vasp_ncl. Set $VASP_NCL or ensure 'vasp_ncl' is in PATH."
    else:
        exe_hint = "${VASP_STD:-vasp_std}"
        err_msg = "ERROR: VASP executable not found. Set $VASP_STD or ensure 'vasp_std' is in PATH."

    script = f"""#!/usr/bin/env bash
set -e
set -o pipefail

if [ -f /home/shahi/bin/dft_tools/core_affinity.sh ]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi

# Configure in your shell if needed:
#   export NPROCS=4
#   export OMP_NUM_THREADS=2
#   export VASP_RANKFILE=/tmp/dft_openmpi_ecore_rankfile_$USER_4x2
#   export VASP_STD=/path/to/vasp_std
#   export VASP_NCL=/path/to/vasp_ncl   # required for SOC/noncollinear

exe={exe_hint}

# Resolve executable: allow either an absolute/relative path or a command in PATH
if [ -x "$exe" ]; then
  :
elif command -v "$exe" >/dev/null 2>&1; then
  exe="$(command -v "$exe")"
else
  echo "{err_msg}"
  exit 1
fi

NP="${{NPROCS:-${{DFT_NPROCS:-4}}}}"
export OMP_NUM_THREADS="${{OMP_NUM_THREADS:-${{DFT_OMP_NUM_THREADS:-2}}}}"
export OPENBLAS_NUM_THREADS="${{OPENBLAS_NUM_THREADS:-1}}"
export GOTO_NUM_THREADS="${{GOTO_NUM_THREADS:-1}}"
export MKL_NUM_THREADS="${{MKL_NUM_THREADS:-1}}"
export BLIS_NUM_THREADS="${{BLIS_NUM_THREADS:-1}}"
RANKFILE="${{VASP_RANKFILE:-${{DFT_RANKFILE:-}}}}"
if [ -n "$RANKFILE" ] && [ -f "$RANKFILE" ]; then
  mpirun -np "$NP" --map-by "rankfile:file=$RANKFILE" "$exe" 2>&1 | tee vasp.out
else
  mpirun -np "$NP" --bind-to core --map-by core "$exe" 2>&1 | tee vasp.out
fi
"""
    p = step_dir / "run.sh"
    _write_text(p, script)
    _make_executable(p)



def run_vaspkit_interactive() -> None:
    """
    Launch VASPKIT in a chosen working directory.
    This just runs the external 'vaspkit' command (or $VASPKIT if set) in your terminal.
    """
    print(hr("="))
    print("Run VASPKIT (external program)")
    print(hr("="))
    wd = ask("Working directory", os.getcwd()).strip()
    exe = os.environ.get("VASPKIT", "vaspkit")

    wd_path = Path(wd).expanduser().resolve()
    try:
        print(f"Launching: {exe} (cwd={wd_path})")
        subprocess.run([exe], cwd=str(wd_path), check=False)
    except FileNotFoundError:
        print(f"ERROR: '{exe}' not found. Set $VASPKIT or ensure 'vaspkit' is in PATH.")
    except Exception as e:
        print(f"ERROR running VASPKIT: {e}")

    # If this looks like a workflow band folder, try to promote VASPKIT outputs.
    # (VASPKIT often writes PRIMCELL.vasp and KPATH.in for band workflows.)
    try:
        name = wd_path.name.lower()
        if ("band" in name) or name.startswith("04_band"):
            case_dir = wd_path.parent
            if case_dir.exists():
                _promote_vaspkit_band_outputs(case_dir, wd_path)
    except Exception:
        pass


# -----------------------------
# Workflow runner (step-by-step execution + VASPKIT + py4vasp plotting)
# -----------------------------

def _detect_soc_from_incar(incar: Path) -> bool:
    """Best-effort: detect SOC/noncollinear run from INCAR (LSORBIT = .TRUE.)."""
    try:
        t = incar.read_text(encoding="utf-8", errors="ignore").upper()
    except Exception:
        return False
    m = re.search(r"\bLSORBIT\b\s*=\s*\.?TRUE\.?", t)
    return bool(m)


def _run_in_dir(cmd: Sequence[str], cwd: Path, env: Optional[Dict[str, str]] = None) -> int:
    """Run a command in a directory; returns returncode (never raises)."""
    try:
        p = subprocess.run(list(cmd), cwd=str(cwd), env=env or os.environ.copy(), check=False)
        return int(p.returncode)
    except FileNotFoundError:
        print(f"ERROR: command not found: {cmd[0]}")
        return 127
    except Exception as e:
        print(f"ERROR running command {cmd}: {e}")
        return 1


def _copy_with_confirm(src: Path, dst: Path, *, label: str = "") -> None:
    """Copy src -> dst with overwrite prompt."""
    if not src.exists():
        print(f"Missing source: {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not ask_yes_no(f"Overwrite existing {label or dst.name}?", default=True):
            return
    try:
        shutil.copy2(src, dst)
        print(f"Copied: {src.name} -> {dst}")
    except Exception as e:
        print(f"Failed to copy {src} -> {dst}: {e}")


def _find_step_dir(case_dir: Path, candidates: Sequence[str]) -> Optional[Path]:
    for name in candidates:
        if any(ch in name for ch in "*?[]"):
            matches = sorted(p for p in case_dir.glob(name) if p.is_dir())
            if matches:
                return matches[0]
        else:
            p = case_dir / name
            if p.is_dir():
                return p
    return None


def _discover_case_dirs(root: Path) -> List[Path]:
    """
    Discover 'case' directories by finding known step-folder patterns containing INCAR.
    Returns a list of case dirs (e.g. .../P0, .../P2, etc.).
    """
    patterns = [
        "01_relax/INCAR",
        "01_relax_ions/INCAR",
        "02_scf/INCAR",
        "02_scf_*/INCAR",
        "02_scf_soc/INCAR",
        "03_dos/INCAR",
        "03_dos_*/INCAR",
        "03_dos_soc/INCAR",
        "04_band/INCAR",
        "04_band_*/INCAR",
        "04_band_soc/INCAR",
        "05_wannier_*/INCAR",
        "05_optics/INCAR",
        "05_optics_*/INCAR",
        "05_optics_soc/INCAR",
    ]
    cases: set[Path] = set()
    for pat in patterns:
        for incar in root.glob(f"**/{pat}"):
            try:
                cases.add(incar.parent.parent.resolve())
            except Exception:
                pass
    return sorted(cases)


def _default_vasp_workflow_root() -> Path:
    """Default to the terminal's current working directory."""
    env_root = os.environ.get("VASP_WORKFLOW_ROOT") or os.environ.get("DFT_VASP_WORKFLOW_ROOT")
    if env_root:
        return Path(env_root).expanduser()
    return Path(os.getcwd())


def _kpoints_is_line_mode(kpoints_path: Path) -> bool:
    try:
        txt = kpoints_path.read_text(encoding="utf-8", errors="ignore").lower()
        return ("line-mode" in txt) or ("line mode" in txt)
    except Exception:
        return False


def _kpoints_is_placeholder(kpoints_path: Path) -> bool:
    """Detect the placeholder KPOINTS created by this wizard."""
    try:
        txt = kpoints_path.read_text(encoding="utf-8", errors="ignore").lower()
    except Exception:
        return False
    return "kpoints placeholder" in txt or "placeholder" in txt


def _infer_system_kind_from_case(case_dir: Path) -> str:
    """Best-effort guess: 'bulk' or 'slab' from directory naming."""
    s = str(case_dir).lower()
    if "slab" in s or "surface" in s:
        return "slab"
    return "bulk"


def _detect_vaspkit_version(exe: str) -> Optional[str]:
    """Try to extract VASPKIT version string from common flags."""
    for args in ([exe, "-v"], [exe, "--version"], [exe, "-version"], [exe, "-V"]):
        try:
            p = subprocess.run(args, capture_output=True, text=True, check=False)
        except FileNotFoundError:
            return None
        except Exception:
            continue
        out = (p.stdout or "") + "\n" + (p.stderr or "")
        m = re.search(r"(\d+\.\d+(?:\.\d+)*)", out)
        if m:
            return m.group(1)
    return None


def _print_vaspkit_band_kpath_instructions(case_dir: Path, band_dir: Path, exe: str) -> None:
    """Print version-aware VASPKIT instructions to create a line-mode band KPOINTS."""
    system_kind = _infer_system_kind_from_case(case_dir)
    ver = _detect_vaspkit_version(exe)
    ver_txt = ver if ver else "unknown"

    print(hr("!"))
    print("BAND KPOINTS check: you need a *line-mode* KPOINTS along a high-symmetry path.")
    print(f"System guess: {system_kind.upper()}   |   VASPKIT version: {ver_txt}")
    print("")
    print("Recommended (works for most recent VASPKIT versions):")
    print(f"  cd {band_dir}")
    print(f"  {exe}")
    print("")
    print("Then at the VASPKIT prompt, run these tasks (type the number and press Enter):")
    print("  302   → Generate k-path helper files (often KPATH.in or KPOINT.in) + PRIMCELL.vasp")
    print("  303   → Generate the final line-mode KPOINTS for band structure (from that helper file)")
    print("")
    print("Notes:")
    print("  - Some VASPKIT menus write KPOINT.in (not KPATH.in). This wizard can auto-promote KPOINT.in -> KPOINTS if it is line-mode.")
    print("  - If VASPKIT writes PRIMCELL.vasp, you typically must copy PRIMCELL.vasp -> POSCAR in the *same* band folder")
    print("    (and make sure the SCF charge density you reuse was generated for the same cell).")
    print("")
    print("If typing 302/303 directly does not work in your version:")
    print("  - First enter the Band-Structure menu (often '3'), then try 302 and 303.")
    if system_kind == "slab":
        print("")
        print("Slab/surface note:")
        print("  - Prefer a 2D surface k-path (kz=0, nk3=1) if VASPKIT offers a 'surface/slab band' option.")
        print("  - Otherwise, SeekPath still provides a valid 3D path; you may replace it with a 2D path manually.")
    print(hr("!"))

def _find_file_case_insensitive(dirpath: Path, filename: str) -> Optional[Path]:
    """Return Path to a file in dirpath matching filename (case-insensitive), else None."""
    target = filename.lower()
    try:
        for p in dirpath.iterdir():
            if p.is_file() and p.name.lower() == target:
                return p
    except Exception:
        return None
    return None


def _looks_like_line_mode_kpoints(path: Path) -> bool:
    """
    Heuristic: does this file look like a VASP line-mode KPOINTS file?
    (Line-mode + Reciprocal are typical for band k-path KPOINTS)
    """
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore").lower()
    except Exception:
        return False
    return (("line-mode" in txt) or ("line mode" in txt)) and ("reciprocal" in txt)


def _read_poscar_lattice_and_natoms(poscar: Path) -> Tuple[Optional[List[List[float]]], Optional[int]]:
    """
    Return (3x3 lattice in Å, natoms) for a POSCAR-like file.
    Best-effort: if parsing fails, return (None, None) partially.
    """
    try:
        lines = [ln.strip() for ln in poscar.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() != ""]
        if len(lines) < 8:
            return None, None
        scale = float(lines[1].split()[0])
        lat = []
        for i in range(2, 5):
            v = [float(x) for x in lines[i].split()[:3]]
            lat.append([scale * v[0], scale * v[1], scale * v[2]])
        # species line may be present
        toks5 = lines[5].split()
        counts_line_idx = 5 if all(t.replace("-", "").isdigit() for t in toks5) else 6
        if counts_line_idx >= len(lines):
            nat = None
        else:
            nat = sum(int(x) for x in lines[counts_line_idx].split() if x.replace("-", "").isdigit())
        return lat, nat
    except Exception:
        return None, None


def _lattice_close(a: Optional[List[List[float]]], b: Optional[List[List[float]]], tol: float = 1e-6) -> bool:
    if a is None or b is None:
        return False
    try:
        for i in range(3):
            for j in range(3):
                if abs(a[i][j] - b[i][j]) > tol:
                    return False
        return True
    except Exception:
        return False


def _poscar_equivalent(poscar_a: Path, poscar_b: Path, tol: float = 1e-6) -> bool:
    """
    True if lattices are (nearly) identical and natoms matches.
    This is conservative; if False, the files may still be symmetrically equivalent,
    but not identical in representation.
    """
    lat_a, nat_a = _read_poscar_lattice_and_natoms(poscar_a)
    lat_b, nat_b = _read_poscar_lattice_and_natoms(poscar_b)
    if nat_a is not None and nat_b is not None and nat_a != nat_b:
        return False
    return _lattice_close(lat_a, lat_b, tol=tol)




# -----------------------------------------------------------------------------
# Element inference + simple heuristics for recommended tags (LMAXMIX, NCORE/KPAR)
# -----------------------------------------------------------------------------
# These heuristics are intentionally conservative and are meant to give you
# reasonable *defaults* (you can always override them in the wizard).
#
# LMAXMIX guideline (VASP users' rule-of-thumb):
#   - s/p-only systems: 2 is usually enough
#   - systems containing d-states (transition metals, many "d" PAWs): 4
#   - systems containing f-states (lanthanides/actinides): 6
# In practice, heavy p-block elements (e.g., Bi) can also benefit from 6 for
# stability when LASPH=.TRUE., so we treat a small set as "heavy" here.

_D_BLOCK_ELEMENTS = {
    # 3d
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    # 4d
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    # 5d
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    # 6d (rare, but included)
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
}

_F_BLOCK_ELEMENTS = {
    # Lanthanides
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    # Actinides
    "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
}

_HEAVY_P_BLOCK_ELEMENTS = {
    # heavy p-block where many users choose LMAXMIX=6 for extra stability
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
}


def _elements_from_poscar(poscar: Path) -> List[str]:
    """
    Try to read element symbols from a VASP5 POSCAR (line 6).
    Returns [] if not found (e.g., VASP4 format).
    """
    try:
        lines = poscar.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []
    if len(lines) < 6:
        return []
    toks = lines[5].split()
    if not toks:
        return []
    # VASP5: element symbols on line 6; VASP4: numbers on line 6.
    if all(re.match(r"^[A-Za-z][A-Za-z0-9]*$", t) for t in toks):
        # normalize capitalization (Bi, Sb, Te, ...)
        out: List[str] = []
        for t in toks:
            t = t.strip()
            if not t:
                continue
            if len(t) == 1:
                out.append(t.upper())
            else:
                out.append(t[0].upper() + t[1:].lower())
        return out
    return []


def _elements_from_potcar(potcar: Path) -> List[str]:
    """
    Extract element symbols from POTCAR TITEL lines.
    Works for standard PAW POTCAR concatenations.
    """
    try:
        txt = potcar.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    els: List[str] = []
    for line in txt.splitlines():
        if "TITEL" not in line:
            continue
        # Typical: "TITEL  = PAW_PBE Bi_d 06Sep2000"
        if "=" not in line:
            continue
        rhs = line.split("=", 1)[1].strip()
        toks = rhs.split()
        if len(toks) < 2:
            continue
        potname = toks[1]  # "Bi_d", "Te", ...
        el = potname.split("_", 1)[0].strip()
        if not el:
            continue
        if len(el) == 1:
            el = el.upper()
        else:
            el = el[0].upper() + el[1:].lower()
        if el not in els:
            els.append(el)
    return els


def _infer_elements_for_recommendations(work_dir: Path, potcar_path_str: Optional[Path | str]) -> List[str]:
    """
    Best-effort inference of element list for heuristic recommendations:
      POSCAR (preferred) -> POTCAR -> [].
    """
    poscar = work_dir / "POSCAR"
    if poscar.exists():
        els = _elements_from_poscar(poscar)
        if els:
            return els

    if not potcar_path_str:
        return []

    potcar_path = Path(potcar_path_str).expanduser()
    if not potcar_path.is_absolute():
        potcar_path = (work_dir / potcar_path).resolve()

    if potcar_path.exists():
        els = _elements_from_potcar(potcar_path)
        if els:
            return els

    return []



def _poscar_species_and_counts(poscar: Path) -> Tuple[List[str], List[int]]:
    """Parse POSCAR (VASP5 preferred; VASP4 supported) and return (species, counts).

    If element symbols are missing (VASP4 style), species may be [].
    """
    try:
        lines = poscar.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return ([], [])
    if len(lines) < 7:
        return ([], [])

    def _is_number(tok: str) -> bool:
        try:
            float(tok)
            return True
        except Exception:
            return False

    toks5 = lines[5].split()
    if not toks5:
        return ([], [])

    # VASP5: line 6 is element symbols, line 7 is counts
    if all(_is_number(t) for t in toks5):
        # VASP4: line 6 already counts
        species: List[str] = []
        try:
            counts = [int(round(float(t))) for t in toks5]
        except Exception:
            counts = []
        return (species, counts)

    species = toks5
    toks6 = lines[6].split() if len(lines) > 6 else []
    try:
        counts = [int(round(float(t))) for t in toks6]
    except Exception:
        counts = []
    return (species, counts)


def _potcar_zvals(potcar: Path) -> List[float]:
    """Extract ZVAL from POTCAR (one per potential, in order)."""
    try:
        txt = potcar.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []
    zvals: List[float] = []
    # POTCAR formats vary. Common examples:
    #   "ZVAL   =   15.000    ..."              (ZVAL at start of line)
    #   "POMASS = ...; ZVAL = 5.000 ..."        (ZVAL mid-line)
    # So we search for ZVAL anywhere on the line.
    rx = re.compile(r"\bZVAL\s*=\s*([0-9Ee+\-\.]+)")
    for line in txt:
        m = rx.search(line)
        if m:
            try:
                zvals.append(float(m.group(1)))
            except Exception:
                pass
    return zvals


def _estimate_valence_electrons_from_poscar_potcar(poscar: Path, potcar: Path) -> Optional[float]:
    """Estimate total valence electrons using POSCAR counts and POTCAR ZVAL.

    This is the number used by VASP for band filling and thus for a good NBANDS guess.
    Returns None if parsing fails or POTCAR/POSCAR mismatch.
    """
    species, counts = _poscar_species_and_counts(poscar)
    if not counts:
        return None

    zvals = _potcar_zvals(potcar)
    if not zvals:
        return None

    # If POSCAR species line is missing (VASP4), try to infer element names from POTCAR
    if not species:
        species = _elements_from_potcar(potcar) or []

    # Align by order (POSCAR order must match POTCAR concatenation order).
    if len(zvals) != len(counts):
        # Sometimes POTCAR contains multiple datasets; try to truncate/align conservatively.
        if len(zvals) > len(counts):
            zvals = zvals[: len(counts)]
        else:
            return None

    nelect = 0.0
    for c, z in zip(counts, zvals):
        nelect += float(c) * float(z)
    return nelect


def _recommend_nbands(nelect: float, soc: bool, purpose: str) -> int:
    """Heuristic NBANDS recommendation from estimated valence electrons.

    Rules:
      - no-SOC: each band holds 2 electrons → n_occ = ceil(nelect/2)
      - SOC (noncollinear): each band holds 1 electron (spinor) → n_occ = ceil(nelect)

    For BANDS:
      - no-SOC: ~1.3× occupied (matches typical 50–60 for ~40 occupied)
      - SOC:   ~1.8× occupied (more empty bands, common for heavy TI materials)

    For OPTICS:
      - usually needs more empty bands (interband transitions) → ~2.0× occupied.
    """
    if nelect <= 0:
        return 0
    n_occ = int(math.ceil(nelect if soc else (nelect / 2.0)))

    purpose_u = (purpose or "").strip().lower()
    if purpose_u == "optics":
        factor = 2.0
        min_extra = 60 if soc else 20
    else:
        # band/default
        factor = 1.8 if soc else 1.3
        min_extra = 40 if soc else 10

    nb = int(math.ceil(n_occ * factor))
    nb = max(nb, n_occ + min_extra)
    return nb


def _suggest_lmaxmix(elements: Sequence[str]) -> int:
    """
    Return a reasonable default LMAXMIX (2/4/6) based on element symbols.
    """
    els = set(elements)
    if els & _F_BLOCK_ELEMENTS:
        return 6
    if els & _HEAVY_P_BLOCK_ELEMENTS:
        return 6
    if els & _D_BLOCK_ELEMENTS:
        return 4
    # default for sp systems
    return 2


def _suggest_ncore(nprocs: int) -> int:
    """
    Heuristic: choose a divisor of nprocs that is closest to sqrt(nprocs).
    Common rule-of-thumb for VASP NCORE.
    """
    if nprocs <= 1:
        return 1
    target = math.sqrt(nprocs)
    divisors = [d for d in range(1, nprocs + 1) if nprocs % d == 0]
    # choose divisor closest to sqrt; if tie, choose the smaller one
    divisors.sort(key=lambda d: (abs(d - target), d))
    return divisors[0]

def _incar_has_icharg11(incar: Path) -> bool:
    try:
        txt = incar.read_text(encoding="utf-8", errors="ignore").lower()
    except Exception:
        return False
    return re.search(r"^\s*icharg\s*=\s*11\b", txt, flags=re.MULTILINE) is not None

def _incar_get_tag_value(incar: Path, tag: str) -> Optional[str]:
    """Get a tag value from INCAR (first match). Returns the raw string (without comments)."""
    try:
        lines = incar.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return None
    rx = re.compile(rf"^\s*{re.escape(tag)}\s*=\s*([^!#;]+)")
    for line in lines:
        line = line.strip()
        if not line or line.startswith(("#", "!", ";")):
            continue
        m = rx.search(line)
        if m:
            return m.group(1).strip()
    return None


def _incar_get_int_tag(incar: Path, tag: str) -> Optional[int]:
    v = _incar_get_tag_value(incar, tag)
    if v is None:
        return None
    try:
        return int(float(v.split()[0]))
    except Exception:
        return None


def _promote_vaspkit_band_outputs(case_dir: Path, band_dir: Path) -> None:
    """
    After running VASPKIT in a *band* folder, it may write helper files such as:
      - KPATH.in / KPOINT.in / KPOINTS.in  (sometimes already in VASP line-mode format; sometimes intermediate)
      - PRIMCELL.vasp                     (standardized primitive cell for the suggested k-path)

    This helper tries to:
      1) Promote a VASPKIT-produced k-path file -> KPOINTS
         (only when the candidate *looks like* a real VASP line-mode KPOINTS file).
      2) Copy PRIMCELL.vasp -> POSCAR (with backup) when needed for the suggested k-path.
         If ICHARG=11 and CHGCAR already exists in the band folder, we warn and ask for confirmation.
    """
    kpts = band_dir / "KPOINTS"

    # ---- 1) Promote VASPKIT k-path file -> KPOINTS ----
    # Common filenames observed across VASPKIT versions/menus:
    cand_names = ["KPOINT.in", "KPOINTS.in", "KPATH.in"]
    found: List[Path] = []
    for nm in cand_names:
        p = _find_file_case_insensitive(band_dir, nm)
        if p and p.exists():
            found.append(p)

    chosen: Optional[Path] = None
    for p in found:
        if _looks_like_line_mode_kpoints(p):
            chosen = p
            break

    if chosen is not None:
        needs_k = (not kpts.exists()) or _kpoints_is_placeholder(kpts) or (not _kpoints_is_line_mode(kpts))
        if needs_k:
            try:
                shutil.copy2(chosen, kpts)
                print(f"Auto-fix: Copied {chosen.name} -> KPOINTS (line-mode band path).")
            except Exception as e:
                print(f"Auto-fix failed copying {chosen.name} -> KPOINTS: {e}")

    # If we found candidate files but none of them look like a real line-mode KPOINTS, do not overwrite.
    if found and chosen is None:
        # Only nag if current KPOINTS is missing/bad/placeholder
        if (not kpts.exists()) or _kpoints_is_placeholder(kpts) or (not _kpoints_is_line_mode(kpts)):
            names = ", ".join(p.name for p in found)
            print("Note: VASPKIT produced a k-path helper file, but it does NOT look like a VASP line-mode KPOINTS file.")
            print(f"      Found: {names}")
            print("      In many VASPKIT versions you must run task 303 to generate the final line-mode KPOINTS.")
            print("      (We did NOT overwrite KPOINTS automatically in this case.)")

    # ---- 2) PRIMCELL.vasp -> POSCAR ----
    prim = _find_file_case_insensitive(band_dir, "PRIMCELL.vasp")
    poscar = band_dir / "POSCAR"
    if prim and poscar.exists():
        # If identical, nothing to do.
        try:
            same = _poscar_equivalent(poscar, prim, tol=1e-6)
        except Exception:
            same = False
        if same:
            return

        print(hr("!"))
        print("VASPKIT wrote PRIMCELL.vasp (standardized primitive cell for the suggested k-path).")
        print("For the suggested k-path, the safest workflow is:")
        print("  - run SCF on PRIMCELL.vasp, then")
        print("  - run BAND (ICHARG=11) on the same PRIMCELL.vasp + line-mode KPOINTS.")
        print("")

        risky = _incar_has_icharg11(band_dir / "INCAR") and (band_dir / "CHGCAR").exists()
        if risky:
            print("WARNING: Your BAND folder has ICHARG=11 and a CHGCAR file.")
            print("         If you replace POSCAR with PRIMCELL.vasp and PRIMCELL differs from the SCF cell,")
            print("         the CHGCAR may no longer match. You should regenerate SCF/CHGCAR for PRIMCELL first.")
        print(hr("!"))

        # Auto-copy when not risky; otherwise ask (default YES).
        if (not risky) or ask_yes_no("Copy PRIMCELL.vasp -> POSCAR in this BAND folder now? (recommended for VASPKIT k-path)", True):
            try:
                backup = band_dir / "POSCAR.orig"
                if not backup.exists():
                    shutil.copy2(poscar, backup)
                shutil.copy2(prim, poscar)
                print("Copied PRIMCELL.vasp -> POSCAR (backup saved as POSCAR.orig).")
            except Exception as e:
                print(f"Failed copying PRIMCELL.vasp -> POSCAR: {e}")

def _auto_check_and_fix_band_kpoints(case_dir: Path, band_dir: Path, env: Dict[str, str]) -> bool:
    """
    Auto-check BAND/KPOINTS before running:
      - If missing, not line-mode, or wizard placeholder: print VASPKIT instructions and offer to launch VASPKIT.
    Returns True if user wants to proceed with running BAND, False to abort that run.
    """
    kpts = band_dir / "KPOINTS"
    exe = os.environ.get("VASPKIT", "vaspkit")

    if not kpts.exists():
        print("BAND step is missing KPOINTS.")
        _print_vaspkit_band_kpath_instructions(case_dir, band_dir, exe)
        if ask_yes_no("Launch VASPKIT now to generate KPATH/KPOINTS?", True):
            _run_in_dir([exe], cwd=band_dir, env=env)
            _promote_vaspkit_band_outputs(case_dir, band_dir)
        if not kpts.exists():
            print("KPOINTS still missing after VASPKIT.")
            return ask_yes_no("Continue running BAND anyway? (not recommended)", False)
        # fall through to check contents

    needs_fix = (not _kpoints_is_line_mode(kpts)) or _kpoints_is_placeholder(kpts)
    if not needs_fix:
        return True

    # Explain why we stopped
    if _kpoints_is_placeholder(kpts):
        print("Your BAND/KPOINTS looks like the wizard placeholder (not a real high-symmetry path).")
    else:
        print("Your BAND/KPOINTS is NOT line-mode (it looks like a regular Monkhorst-Pack mesh).")

    _print_vaspkit_band_kpath_instructions(case_dir, band_dir, exe)

    if ask_yes_no("Open VASPKIT now in the BAND folder to generate/replace KPOINTS?", True):
        _run_in_dir([exe], cwd=band_dir, env=env)
        _promote_vaspkit_band_outputs(case_dir, band_dir)

    # Re-check
    if kpts.exists() and _kpoints_is_line_mode(kpts) and not _kpoints_is_placeholder(kpts):
        print("OK: BAND/KPOINTS now appears to be a real line-mode file.")
        return True

    print("WARNING: BAND/KPOINTS still does not look like a proper line-mode k-path.")
    return ask_yes_no("Continue running BAND anyway?", False)


def _status_line(step_dir: Optional[Path], key_outputs: Sequence[str]) -> str:
    if not step_dir or not step_dir.exists():
        return "MISSING"
    ok = []
    miss = []
    for f in key_outputs:
        if (step_dir / f).exists():
            ok.append(f)
        else:
            miss.append(f)
    if miss:
        return f"PARTIAL (have {', '.join(ok)})" if ok else "NOT RUN"
    return "OK"


def py4vasp_plot_in_dir(step_dir: Path) -> None:
    """
    Plot DOS / band / dielectric function using py4vasp.
    Writes an interactive HTML plot into the same folder.
    """
    h5 = step_dir / "vaspout.h5"
    if not h5.exists():
        print("py4vasp requires 'vaspout.h5' (VASP 6 + HDF5 build).")
        print("If your VASP does not write it, use VASPKIT plotting instead, or enable HDF5 output in VASP.")
        return

    try:
        import py4vasp  # type: ignore
    except Exception:
        print("py4vasp is not installed in this Python environment.")
        print("Install (recommended in a venv):")
        print("  python3 -m venv venv && source venv/bin/activate")
        print("  pip install -U pip")
        print("  pip install py4vasp")
        return

    try:
        calc = py4vasp.Calculation.from_path(str(step_dir))
    except Exception as e:
        print(f"Failed to load py4vasp calculation from {step_dir}: {e}")
        return

    plots = [
        ("DOS", "dos"),
        ("Band structure", "band"),
        ("Dielectric function (optics)", "dielectric_function"),
    ]
    sel = choose("Select what to plot", [(a, b, "") for a, b in plots], default_index=0)
    attr = sel if isinstance(sel, str) else str(sel)

    if not hasattr(calc, attr):
        print(f"py4vasp calculation has no attribute '{attr}'. Available keys may differ by VASP version/output.")
        return

    obj = getattr(calc, attr)
    try:
        graph = obj.plot()
    except Exception as e:
        print(f"Plot failed: {e}")
        return

    out = step_dir / f"{attr}.html"
    try:
        fig = graph.to_plotly() if hasattr(graph, "to_plotly") else graph
        if hasattr(fig, "write_html"):
            fig.write_html(str(out))
        elif hasattr(fig, "to_html"):
            out.write_text(fig.to_html(), encoding="utf-8")
        else:
            print("Don't know how to write this plot object to HTML. Please update py4vasp/plotly.")
            return
        print(f"Wrote: {out}")
    except Exception as e:
        print(f"Failed to write plot HTML: {e}")



def workflow_runner_interactive(root: Optional[Path] = None) -> None:
    """
    Interactive workflow runner for workflows generated by this script.

    Supports:
      - single pipeline (only 02_scf* etc) AND dual pipelines (02_scf + 02_scf_soc).
      - step-by-step preparation (copy CONTCAR → POSCAR; copy CHGCAR/WAVECAR → post-SCF steps)
      - running via run.sh (mpirun wrapper generated by this script)
      - launching VASPKIT in any step folder (with band KPOINTS help)
      - plotting via py4vasp (if vaspout.h5 exists)
      - extending an existing workflow (create missing SCF/DOS/BAND/OPTICS step folders later)

    Notes:
      - This runner does NOT execute VASPKIT menu numbers automatically (VASPKIT is interactive),
        but it prints the recommended menu sequence and can launch VASPKIT in the right folder.
    """
    print(hr("="))
    print("VASP workflow manager / runner (step-by-step)")
    print("Helps you:")
    print("  - prepare next step inputs (copy CONTCAR/CHGCAR/WAVECAR)")
    print("  - run VASP step folders using run.sh (mpirun)")
    print("  - launch VASPKIT in a step folder (with band KPATH/KPOINTS guidance)")
    print("  - plot using py4vasp (writes .html plots)")
    print("  - extend an existing workflow later (add missing step folders)")
    print(hr("="))

    if root is None:
        default_root = _default_vasp_workflow_root()
        root = Path(ask("Workflow root directory (contains *_bulk/*, *_slab/*, or bulk_pressure_workflow*/P*)", str(default_root))).expanduser().resolve()
    else:
        root = Path(root).expanduser().resolve()

    if not root.exists():
        print(f"ERROR: {root} does not exist.")
        return

    cases = _discover_case_dirs(root)
    if not cases:
        print("No workflow cases found under this root.")
        print("Tip: generate a workflow first via the workflow wizard.")
        return

    labels: List[Tuple[str, Path, str]] = []
    for c in cases:
        try:
            labels.append((str(c.relative_to(root)), c, ""))
        except Exception:
            labels.append((str(c), c, ""))

    case_dir = choose("Select a workflow case directory", labels, default_index=0)
    case_dir = case_dir if isinstance(case_dir, Path) else Path(case_dir)

    nprocs_default = int(os.environ.get("NPROCS", "8") or "8")
    nprocs = ask_int("MPI cores (NPROCS)", nprocs_default, minv=1)
    env = os.environ.copy()
    env["NPROCS"] = str(nprocs)

    def _refresh_step_dirs() -> Dict[str, Optional[Path]]:
        """Re-scan the selected case dir for known step folders (supports dual pipelines)."""
        relax = _find_step_dir(case_dir, ["01_relax_ions", "01_relax"])

        # no-SOC pipeline. Prefer mBJ if multiple generated pipelines exist.
        scf0 = _find_step_dir(case_dir, ["02_scf_pbe_mbj", "02_scf_pbe", "02_scf"])
        dos0 = _find_step_dir(case_dir, ["03_dos_pbe_mbj", "03_dos_pbe", "03_dos"])
        band0 = _find_step_dir(case_dir, ["04_band_pbe_mbj", "04_band_pbe", "04_band"])
        opt0 = _find_step_dir(case_dir, ["05_optics_pbe_mbj", "05_optics_pbe", "05_optics"])
        wan0 = _find_step_dir(case_dir, ["05_wannier_pbe_mbj", "05_wannier_pbe", "05_wannier"])

        # SOC pipeline. Prefer mBJ+SOC if multiple generated pipelines exist.
        scfs = _find_step_dir(case_dir, ["02_scf_pbe_mbj_soc", "02_scf_pbe_soc", "02_scf_soc", "11_scf_soc"])
        doss = _find_step_dir(case_dir, ["03_dos_pbe_mbj_soc", "03_dos_pbe_soc", "03_dos_soc", "12_dos_soc"])
        bands = _find_step_dir(case_dir, ["04_band_pbe_mbj_soc", "04_band_pbe_soc", "04_band_soc", "13_band_soc"])
        opts = _find_step_dir(case_dir, ["05_optics_pbe_mbj_soc", "05_optics_pbe_soc", "05_optics_soc", "14_optics_soc"])
        wans = _find_step_dir(case_dir, ["05_wannier_pbe_mbj_soc", "05_wannier_pbe_soc", "05_wannier_soc"])

        return {
            "relax": relax,
            "scf_nosoc": scf0,
            "dos_nosoc": dos0,
            "band_nosoc": band0,
            "opt_nosoc": opt0,
            "wannier_nosoc": wan0,
            "scf_soc": scfs,
            "dos_soc": doss,
            "band_soc": bands,
            "opt_soc": opts,
            "wannier_soc": wans,
        }

    def _ensure_runsh(step: Path) -> None:
        runsh = step / "run.sh"
        if runsh.exists():
            return
        incar = step / "INCAR"
        soc = _detect_soc_from_incar(incar) if incar.exists() else ("soc" in step.name.lower())
        write_step_run_script(step, soc=soc)

    def _band_extra(bdir: Optional[Path]) -> str:
        if not bdir or not (bdir / "KPOINTS").exists():
            return ""
        kp = bdir / "KPOINTS"
        if _kpoints_is_placeholder(kp):
            return " (KPOINTS placeholder)"
        if _kpoints_is_line_mode(kp):
            return " (line-mode)"
        return " (KPOINTS not line-mode)"

    def _pick_pipeline(which: str = "SCF") -> str:
        """
        Return 'nosoc', 'soc', or 'both' depending on available dirs.
        Used by prepare/copy helpers.
        """
        steps = _refresh_step_dirs()
        have_n = steps.get("scf_nosoc") is not None
        have_s = steps.get("scf_soc") is not None

        if have_n and have_s:
            return choose(
                f"Select pipeline for {which}",
                [
                    ("Non-SOC pipeline", "nosoc", "Uses 02_scf → 03_dos/04_band/05_optics"),
                    ("SOC pipeline", "soc", "Uses 02_scf_soc → 03_dos_soc/04_band_soc/05_optics_soc"),
                    ("Both", "both", "Do the same action for both pipelines"),
                ],
                default_index=1,
            )
        if have_s and not have_n:
            return "soc"
        if have_n and not have_s:
            return "nosoc"
        return "nosoc"

    def _extend_workflow_interactive() -> None:
        """
        Create missing step folders (SCF/DOS/BAND/OPTICS) for the selected case,
        optionally for all sibling cases (pressure series).
        """
        print(hr("-"))
        print("Extend workflow: create missing step folders")
        print("This does NOT run VASP; it only generates folders + INCAR/KPOINTS/run.sh.")
        print(hr("-"))

        # Scope: this case only vs all cases in same system root (e.g. all pressures)
        scope = choose(
            "Apply extension to",
            [
                ("This case only", "ONE", f"Only: {case_dir.name}"),
                ("All sibling cases in this system", "SIBLINGS", f"All pressures under: {case_dir.parent}"),
            ],
            default_index=0,
        )

        if scope == "SIBLINGS":
            targets = sorted([p for p in case_dir.parent.iterdir() if p.is_dir()])
        else:
            targets = [case_dir]

        # Which pipeline(s)
        pipeline = choose(
            "Which electronic pipeline(s) to add folders for?",
            [
                ("Non-SOC pipeline", "nosoc", "Create 02_scf/03_dos/04_band/05_optics"),
                ("SOC pipeline", "soc", "Create 02_scf_soc/03_dos_soc/04_band_soc/05_optics_soc"),
                ("Both", "both", "Create both pipelines"),
            ],
            default_index=1,
        )

        # Which steps
        want_scf = ask_yes_no("Create/ensure SCF step folder?", True)
        want_dos = ask_yes_no("Create/ensure DOS step folder?", True)
        want_band = ask_yes_no("Create/ensure BAND step folder?", True)
        want_opt = ask_yes_no("Create/ensure OPTICS step folder?", False)

        if (want_dos or want_band or want_opt) and not want_scf:
            print("DOS/BAND/OPTICS require SCF (CHGCAR). Enabling SCF folder creation.")
            want_scf = True

        # Determine system kind once (bulk/slab) and slab dipole defaults
        system_kind = _infer_system_kind_from_case(case_dir)

        # Try to infer defaults from existing INCAR (prefer SCF if present, else relax)
        def _infer_defaults_from_any_step(td: Path) -> Dict[str, str]:
            for cand in [
                td / "02_scf_soc" / "INCAR",
                td / "11_scf_soc" / "INCAR",
                td / "02_scf" / "INCAR",
                td / "01_relax_ions" / "INCAR",
                td / "01_relax" / "INCAR",
            ]:
                if cand.exists():
                    try:
                        st = parse_incar_file(cand)
                        return dict(st.tags)
                    except Exception:
                        continue
            return {}

        defaults = _infer_defaults_from_any_step(case_dir)

        # POTCAR hint (optional)
        potcar_hint: Optional[Path] = None
        for cand in [
            (case_dir / "02_scf_soc" / "POTCAR"),
            (case_dir / "11_scf_soc" / "POTCAR"),
            (case_dir / "02_scf" / "POTCAR"),
            (case_dir / "01_relax_ions" / "POTCAR"),
            (case_dir / "01_relax" / "POTCAR"),
        ]:
            if cand.exists():
                potcar_hint = cand
                break

        # Global settings
        encut_default = None
        try:
            if "ENCUT" in defaults:
                encut_default = int(float(defaults["ENCUT"]))
        except Exception:
            encut_default = None

        if encut_default is None:
            # allow ENMAX suggestion if POTCAR exists
            if potcar_hint and potcar_hint.exists():
                enmax = parse_potcar_enmax(potcar_hint)
                if enmax:
                    encut_default = int(math.ceil(1.30 * float(enmax)))
        if encut_default is None:
            encut_default = 520

        encut = ask_int("ENCUT (eV)", encut_default, minv=100)
        prec = (defaults.get("PREC") or "Accurate").strip()
        lreal = (defaults.get("LREAL") or ".FALSE.").strip()
        addgrid = str(defaults.get("ADDGRID", ".TRUE.")).strip().upper() in (".TRUE.", "TRUE", "T", "1")
        lasph = str(defaults.get("LASPH", ".TRUE.")).strip().upper() in (".TRUE.", "TRUE", "T", "1")

        # XC / vdW
        gga = defaults.get("GGA")
        gga = gga.strip() if isinstance(gga, str) and gga.strip() else None
        try:
            ivdw = int(float(defaults.get("IVDW", "0")))
        except Exception:
            ivdw = 0

        # Magnetism defaults
        try:
            ispin_default = int(float(defaults.get("ISPIN", "1")))
        except Exception:
            ispin_default = 1
        magmom_default = defaults.get("MAGMOM")

        # SOC defaults
        saxis_default = defaults.get("SAXIS", "0 0 1")
        try:
            isym_soc_default = int(float(defaults.get("ISYM", "0")))
        except Exception:
            isym_soc_default = 0
        try:
            lmaxmix_default = int(float(defaults.get("LMAXMIX", "4")))
        except Exception:
            lmaxmix_default = 4

        # Smearing helpers (simple)
        # Smearing helpers (interactive)
        def _prompt_smearing(label: str, ismear_def: int, sigma_def: float) -> Tuple[int, float]:
            print(hr("-"))
            print(f"{label} smearing / occupations")
            print("  Common choices:")
            print("    - ISMEAR=0  + SIGMA=0.05  : safe default / semiconductors")
            print("    - ISMEAR=1  + SIGMA=0.20  : metals (often for relax/SCF)")
            print("    - ISMEAR=-5               : tetrahedron+Blöchl (accurate DOS/energies; use Γ-centered mesh)")
            ismear = choose_ismear(f"ISMEAR for {label} (default {ismear_def})", ismear_def)
            sigma = choose_sigma(f"SIGMA for {label} (eV) (default {sigma_def:g})", sigma_def)
            return ismear, sigma

        # Step settings (only ask for steps being created)
        ediff_scf = 1e-7
        ismear_scf = 0
        sigma_scf = 0.05

        ediff_dos = 1e-7
        ismear_dos = -5
        sigma_dos = 0.05
        nedos = 2000
        lorbit = 11

        ediff_band = 1e-7
        ismear_band = 0
        sigma_band = 0.05

        ediff_opt = 1e-7
        ismear_opt = 0
        sigma_opt = 0.05
        cshift_opt = 0.1
        nedos_opt = 2000
        nbands_opt: Optional[int] = None

        if want_scf:
            ediff_scf = ask_float("EDIFF for SCF", float(defaults.get("EDIFF", "1e-7")))
            ismear_scf, sigma_scf = _prompt_smearing("SCF", int(float(defaults.get("ISMEAR", "0"))), float(defaults.get("SIGMA", "0.05")))
        if want_dos:
            ediff_dos = ask_float("EDIFF for DOS", ediff_scf)
            ismear_dos, sigma_dos = _prompt_smearing("DOS", -5, sigma_scf)
            nedos = ask_int("NEDOS", 2000, minv=100)
            lorbit = ask_int("LORBIT", 11, minv=0, maxv=14)
        if want_band:
            ediff_band = ask_float("EDIFF for BAND", ediff_scf)
            ismear_band, sigma_band = _prompt_smearing("BAND", 0, sigma_scf)
            lorbit = ask_int("LORBIT (for PROCAR/PDOS)", lorbit, minv=0, maxv=14)
        if want_opt:
            ediff_opt = ask_float("EDIFF for OPTICS", ediff_scf)
            ismear_opt, sigma_opt = _prompt_smearing("OPTICS", 0, sigma_scf)
            cshift_opt = ask_float("CSHIFT (eV)", 0.1)
            nedos_opt = ask_int("NEDOS (optics grid)", 2000, minv=100)
            if ask_yes_no("Set NBANDS explicitly for optics?", True):
                nbands_opt = ask_int("NBANDS", 0, minv=0)

        # Dipole correction for slabs
        slab_ldipol = False
        slab_idipol = 3
        if system_kind == "slab":
            slab_ldipol = ask_yes_no("For slab: enable dipole correction (LDIPOL)?", False)
            slab_idipol = ask_int("For slab: IDIPOL", 3, minv=1, maxv=3)

        # Magnetism prompting (only for pipelines being created)
        # Non-SOC pipeline
        ispin_elec = ispin_default
        magmom_col = magmom_default
        if pipeline in ("nosoc", "both"):
            ispin_elec = choose(
                "Non-SOC electronic steps spin (ISPIN)",
                [("ISPIN=1 (nonmag)", 1, ""), ("ISPIN=2 (collinear mag)", 2, "")],
                default_index=(0 if ispin_default == 1 else 1),
            )
            if ispin_elec == 2:
                magmom_col = ask("MAGMOM (collinear)", magmom_default or "").strip() or None

        # SOC pipeline
        saxis = saxis_default
        magmom_soc: Optional[str] = defaults.get("MAGMOM")
        isym_soc = isym_soc_default
        lmaxmix: Optional[int] = lmaxmix_default
        if pipeline in ("soc", "both"):
            saxis = ask("SAXIS", saxis_default).strip() or saxis_default
            isym_soc = ask_int("ISYM (SOC)", isym_soc_default, minv=-1, maxv=3)
            if ask_yes_no("Set LMAXMIX? (d:4, f:6)", True):
                lmaxmix = ask_int("LMAXMIX", lmaxmix_default, minv=0, maxv=6)
            else:
                lmaxmix = None
            if ask_yes_no("Provide SOC MAGMOM vector (3*NIONS) for noncollinear start?", False):
                magmom_soc = ask("MAGMOM (vector)", "").strip() or None
            else:
                magmom_soc = None  # omit unless user sets it

        # KPOINTS meshes (ask once; applied to all targets)
        # Defaults depend on slab/bulk
        if system_kind == "bulk":
            k_scf_def = (11, 11, 11)
            k_dos_def = (15, 15, 15)
            k_opt_def = (15, 15, 15)
        else:
            k_scf_def = (11, 11, 1)
            k_dos_def = (15, 15, 1)
            k_opt_def = (15, 15, 1)

        def _prompt_mesh(label: str, default_mesh: Tuple[int, int, int]) -> Tuple[int, int, int]:
            return _prompt_kmesh(default_mesh)  # uses existing helper

        k_scf = k_scf_def
        k_dos = k_dos_def
        k_opt = k_opt_def
        if want_scf:
            print(hr("-"))
            print("KPOINTS: SCF mesh")
            k_scf = _prompt_mesh("SCF", k_scf_def)
        if want_dos:
            print(hr("-"))
            print("KPOINTS: DOS mesh (dense)")
            k_dos = _prompt_mesh("DOS", k_dos_def)
        if want_opt:
            print(hr("-"))
            print("KPOINTS: OPTICS mesh (dense)")
            k_opt = _prompt_mesh("OPTICS", k_opt_def)

        # Copy POSCAR/POTCAR into new folders
        copy_inputs = ask_yes_no("Copy POSCAR/POTCAR into any NEW step folders (if found)?", True)

        # Determine a source POSCAR/POTCAR for copy, per target case
        def _find_source_file(td: Path, name: str) -> Optional[Path]:
            for cand in [
                td / "02_scf_soc" / name,
                td / "11_scf_soc" / name,
                td / "02_scf" / name,
                td / "01_relax_ions" / name,
                td / "01_relax" / name,
                td / name,
            ]:
                if cand.exists():
                    return cand
            return None

        # Now apply for each target case directory
        for td in targets:
            # pipeline loops
            def _ensure_pipeline(do_soc: bool) -> None:
                if do_soc:
                    scf_name = "02_scf_soc"
                    dos_name = "03_dos_soc"
                    band_name = "04_band_soc"
                    opt_name = "05_optics_soc"
                else:
                    scf_name = "02_scf"
                    dos_name = "03_dos"
                    band_name = "04_band"
                    opt_name = "05_optics"

                # SCF
                if want_scf:
                    step_dir = td / scf_name
                    if not step_dir.exists():
                        step_dir.mkdir(parents=True, exist_ok=True)
                        scf_incar = _build_step_incar_scf(
                            system_kind=system_kind,
                            encut=encut,
                            ivdw=ivdw,
                            gga=gga,
                            do_soc=do_soc,
                            ediff=ediff_scf,
                            ismear=ismear_scf,
                            sigma=sigma_scf,
                            lreal=lreal,
                            prec=prec,
                            addgrid=addgrid,
                            lasph=lasph,
                            ispin=ispin_elec,
                            magmom_collinear=magmom_col,
                            saxis=saxis,
                            magmom_soc=magmom_soc,
                            isym_soc=isym_soc,
                            lmaxmix=lmaxmix,
                            slab_ldipol=slab_ldipol,
                            slab_idipol=slab_idipol,
                        )
                        write_incar_files(scf_incar, step_dir / "INCAR")
                        write_kpoints_mesh(step_dir / "KPOINTS", k_scf, title="SCF mesh", scheme=("Gamma" if k_scf[2] == 1 else "Monkhorst-Pack"))
                        _ensure_runsh(step_dir)
                        _write_text(step_dir / "README.txt", "\n".join([
                            "SCF step (writes CHGCAR/WAVECAR).",
                            "If you performed relaxation: copy CONTCAR from relax → POSCAR here.",
                            "",
                        ]))
                        if copy_inputs:
                            sp = _find_source_file(td, "POSCAR")
                            pp = _find_source_file(td, "POTCAR")
                            _copy_if_exists(sp, step_dir / "POSCAR")
                            _copy_if_exists(pp, step_dir / "POTCAR")

                # DOS
                if want_dos:
                    step_dir = td / dos_name
                    if not step_dir.exists():
                        step_dir.mkdir(parents=True, exist_ok=True)
                        dos_incar = _build_step_incar_dos(
                            system_kind=system_kind,
                            encut=encut,
                            ivdw=ivdw,
                            gga=gga,
                            do_soc=do_soc,
                            ediff=ediff_dos,
                            ismear=ismear_dos,
                            sigma=sigma_dos,
                            nedos=nedos,
                            lorbit=lorbit,
                            lreal=lreal,
                            prec=prec,
                            addgrid=addgrid,
                            lasph=lasph,
                            saxis=saxis,
                            magmom_soc=magmom_soc,
                            isym_soc=isym_soc,
                            lmaxmix=lmaxmix,
                            ispin=ispin_elec,
                            magmom_collinear=magmom_col,
                            slab_ldipol=slab_ldipol,
                            slab_idipol=slab_idipol,
                        )
                        write_incar_files(dos_incar, step_dir / "INCAR")
                        write_kpoints_mesh(step_dir / "KPOINTS", k_dos, title="DOS mesh (dense)", scheme=("Gamma" if k_dos[2] == 1 else "Monkhorst-Pack"))
                        _ensure_runsh(step_dir)
                        _write_text(step_dir / "README.txt", "\n".join([
                            "DOS step (ICHARG=11).",
                            "Copy CHGCAR (and optionally WAVECAR) from SCF step into this folder before running.",
                            "",
                        ]))
                        if copy_inputs:
                            sp = _find_source_file(td, "POSCAR")
                            pp = _find_source_file(td, "POTCAR")
                            _copy_if_exists(sp, step_dir / "POSCAR")
                            _copy_if_exists(pp, step_dir / "POTCAR")

                # BAND
                if want_band:
                    step_dir = td / band_name
                    if not step_dir.exists():
                        step_dir.mkdir(parents=True, exist_ok=True)
                        band_incar = _build_step_incar_band(
                            system_kind=system_kind,
                            encut=encut,
                            ivdw=ivdw,
                            gga=gga,
                            do_soc=do_soc,
                            ediff=ediff_band,
                            ismear=ismear_band,
                            sigma=sigma_band,
                            lorbit=lorbit,
                            lreal=lreal,
                            prec=prec,
                            addgrid=addgrid,
                            lasph=lasph,
                            saxis=saxis,
                            magmom_soc=magmom_soc,
                            isym_soc=isym_soc,
                            lmaxmix=lmaxmix,
                            ispin=ispin_elec,
                            magmom_collinear=magmom_col,
                            slab_ldipol=slab_ldipol,
                            slab_idipol=slab_idipol,
                        )
                        write_incar_files(band_incar, step_dir / "INCAR")
                        write_kpoints_band_placeholder(step_dir / "KPOINTS", system_kind=system_kind)
                        _ensure_runsh(step_dir)
                        _write_text(step_dir / "README.txt", "\n".join([
                            "Band structure step (ICHARG=11).",
                            "Copy CHGCAR (and optionally WAVECAR) from SCF step into this folder before running.",
                            "Replace KPOINTS with a line-mode k-path (recommended: use VASPKIT).",
                            "",
                        ]))
                        if copy_inputs:
                            sp = _find_source_file(td, "POSCAR")
                            pp = _find_source_file(td, "POTCAR")
                            _copy_if_exists(sp, step_dir / "POSCAR")
                            _copy_if_exists(pp, step_dir / "POTCAR")

                # OPTICS
                if want_opt:
                    step_dir = td / opt_name
                    if not step_dir.exists():
                        step_dir.mkdir(parents=True, exist_ok=True)
                        optics_incar = _build_step_incar_optics(
                            system_kind=system_kind,
                            encut=encut,
                            ivdw=ivdw,
                            gga=gga,
                            do_soc=do_soc,
                            ediff=ediff_opt,
                            ismear=ismear_opt,
                            sigma=sigma_opt,
                            nbands=(nbands_opt_soc if do_soc else nbands_opt_nosoc),
                            cshift=cshift_opt,
                            nedos=nedos_opt,
                            lreal=lreal,
                            prec=prec,
                            addgrid=addgrid,
                            lasph=lasph,
                            saxis=saxis,
                            magmom_soc=magmom_soc,
                            isym_soc=isym_soc,
                            lmaxmix=lmaxmix,
                            ispin=ispin_elec,
                            magmom_collinear=magmom_col,
                            slab_ldipol=slab_ldipol,
                            slab_idipol=slab_idipol,
                        )
                        write_incar_files(optics_incar, step_dir / "INCAR")
                        write_kpoints_mesh(step_dir / "KPOINTS", k_opt, title="OPTICS mesh (dense)", scheme=("Gamma" if k_opt[2] == 1 else "Monkhorst-Pack"))
                        _ensure_runsh(step_dir)
                        _write_text(step_dir / "README.txt", "\n".join([
                            "Optical properties step (LOPTICS, ICHARG=11).",
                            "Copy CHGCAR (and optionally WAVECAR) from SCF step into this folder before running.",
                            "Ensure NBANDS is large enough (optics needs many empty bands).",
                            "",
                        ]))
                        if copy_inputs:
                            sp = _find_source_file(td, "POSCAR")
                            pp = _find_source_file(td, "POTCAR")
                            _copy_if_exists(sp, step_dir / "POSCAR")
                            _copy_if_exists(pp, step_dir / "POTCAR")

            if pipeline in ("nosoc", "both"):
                _ensure_pipeline(do_soc=False)
            if pipeline in ("soc", "both"):
                _ensure_pipeline(do_soc=True)

        print("Extension completed. Newly created step folders will appear in the runner status list.")

    def _generated_workflow_pipelines() -> List[str]:
        """Discover generated pipeline suffixes such as pbe_mbj_soc from 02_scf_* folders."""
        pipelines: set[str] = set()
        for prefix in ("02_scf_", "03_dos_", "04_band_", "05_wannier_"):
            for d in sorted(case_dir.glob(f"{prefix}*")):
                if d.is_dir() and len(d.name) > len(prefix):
                    pipelines.add(d.name[len(prefix):])
        preferred = ["pbe_mbj_soc", "pbe_mbj", "pbe_soc", "pbe"]
        ordered = [p for p in preferred if p in pipelines]
        ordered.extend(sorted(p for p in pipelines if p not in set(ordered)))
        return ordered

    def _choose_generated_pipeline(label: str = "pipeline") -> Optional[str]:
        pipelines = _generated_workflow_pipelines()
        if not pipelines:
            print("No generated pipeline folders found in this case.")
            return None
        return choose(
            f"Select {label}",
            [(p, p, "") for p in pipelines],
            default_index=0,
        )

    def _run_generated_script(workdir: Path, script_name: str, args: Sequence[str] = ()) -> int:
        script = workdir / script_name
        if not script.exists():
            print(f"Missing helper script: {script}")
            return 2
        run_env = env.copy()
        if script_name in {"run_everything.sh", "run_wannier.sh", "run_all_pressures.sh", "run_all_pressures_wannier.sh"}:
            notify_default = run_env.get("DFT_NOTIFY", "0") == "1"
            if ask_yes_no("Enable email notification for this helper run?", notify_default):
                run_env["DFT_NOTIFY"] = "1"
            else:
                run_env.pop("DFT_NOTIFY", None)
        cmd = ["bash", script.name] + list(args)
        print(f"Running helper: {' '.join(cmd)}")
        print(f"Working directory: {workdir}")
        return _run_in_dir(cmd, cwd=workdir, env=run_env)

    def _generated_step_dirs() -> List[Path]:
        dirs: List[Path] = []
        for pat in ("01_relax", "02_scf_*", "03_dos_*", "04_band_*", "05_wannier_*", "90_convergence_*"):
            dirs.extend(sorted(p for p in case_dir.glob(pat) if p.is_dir()))
        return dirs

    def _run_generated_workflow_helper_interactive() -> None:
        """Run helper scripts generated by setup_bulk_pressure_mbj_soc.sh."""
        helper_options: List[Tuple[str, str, str]] = []

        def add_if_exists(workdir: Path, script_name: str, label: str, helptext: str = "") -> None:
            if (workdir / script_name).exists():
                helper_options.append((label, f"{workdir}::{script_name}", helptext))

        add_if_exists(case_dir, "generate_potcar_vaspkit.sh", "Generate/copy POTCAR with VASPKIT", "Runs VASPKIT in 01_relax and copies POTCAR to generated folders")
        add_if_exists(case_dir, "prepare_poscar_vaspkit.sh", "Prepare/sync POSCAR with VASPKIT", "Primitive/standard/reformatted POSCAR sync")
        add_if_exists(case_dir, "prepare_followup.sh", "Prepare follow-up inputs", "Copy relaxed POSCAR and SCF CHGCAR/WAVECAR")
        add_if_exists(case_dir, "generate_kmesh_vaspkit.sh", "Generate KPOINTS with VASPKIT", "relax/scf/dos/band/wannier")
        add_if_exists(case_dir, "generate_band_kpath_vaspkit.sh", "Generate BAND KPATH/KPOINTS_OPT with VASPKIT", "Pipeline-specific band path")
        add_if_exists(case_dir, "run_vaspkit.sh", "Launch generated run_vaspkit.sh", "Run VASPKIT in selected generated folder")
        add_if_exists(case_dir, "run_sequence.sh", "Run sequence helper", "Interactive/semi-automatic sequence")
        add_if_exists(case_dir, "run_everything.sh", "Run direct DOS/BAND workflow", "Selected pipeline, optional email notification")
        add_if_exists(case_dir, "run_wannier.sh", "Run Wannier workflow", "Selected pipeline, optional email notification")
        add_if_exists(root, "run_all_pressures.sh", "Run all pressures direct DOS/BAND", "Top-level all-pressure helper")
        add_if_exists(root, "run_all_pressures_wannier.sh", "Run all pressures Wannier", "Top-level all-pressure helper")

        if not helper_options:
            print("No generated workflow helper scripts found for this case/root.")
            return

        print("Select generated workflow helper")
        for i, (label, _, helptext) in enumerate(helper_options, start=1):
            print(f"  {i:2d}) {label}")
            if helptext:
                print(f"      {helptext}")
        while True:
            raw = ask(f"Select 0-{len(helper_options)}", "0").strip().lower()
            if raw in ("0", "b", "back", "q", "quit"):
                return
            try:
                idx = int(raw) - 1
            except ValueError:
                print("Please enter a number, or 0 to go back.")
                continue
            if 0 <= idx < len(helper_options):
                choice = helper_options[idx][1]
                break
            print("Out of range.")
        if "::" not in choice:
            print("Invalid helper selection.")
            return
        workdir_s, script_name = choice.split("::", 1)
        workdir = Path(workdir_s)
        args: List[str] = []

        if script_name in {"run_everything.sh", "run_wannier.sh", "run_all_pressures.sh", "run_all_pressures_wannier.sh", "generate_band_kpath_vaspkit.sh"}:
            pipeline = _choose_generated_pipeline()
            if not pipeline:
                return
            args.append(pipeline)
        elif script_name == "generate_kmesh_vaspkit.sh":
            stage = choose(
                "Select KPOINTS/KPATH target",
                [
                    ("relax", "relax", "01_relax"),
                    ("scf", "scf", "02_scf_<pipeline>"),
                    ("dos", "dos", "03_dos_<pipeline>"),
                    ("band", "band", "04_band_<pipeline> -> KPOINTS_OPT"),
                    ("wannier", "wannier", "05_wannier_<pipeline>"),
                ],
                default_index=0,
            )
            args.append(str(stage))
            if stage != "relax":
                pipeline = _choose_generated_pipeline()
                if not pipeline:
                    return
                args.append(pipeline)
        elif script_name == "run_vaspkit.sh":
            dirs = _generated_step_dirs()
            if not dirs:
                print("No generated step folders found.")
                return
            wd = choose(
                "Select generated folder for VASPKIT",
                [(str(p.relative_to(case_dir)), str(p.relative_to(case_dir)), "") for p in dirs],
                default_index=0,
            )
            purpose_default = "kpath" if "band" in str(wd) else ("poscar" if str(wd) == "01_relax" else "auto")
            purpose = ask("VASPKIT purpose (poscar/potcar/kmesh/kpath/analysis/auto)", purpose_default).strip() or purpose_default
            args.extend([str(wd), purpose])

        rc = _run_generated_script(workdir, script_name, args)
        print(f"Helper finished with exit code {rc}.")

    while True:
        steps = _refresh_step_dirs()
        relax_dir = steps["relax"]
        scf0, dos0, band0, opt0 = steps["scf_nosoc"], steps["dos_nosoc"], steps["band_nosoc"], steps["opt_nosoc"]
        scfs, doss, bands, opts = steps["scf_soc"], steps["dos_soc"], steps["band_soc"], steps["opt_soc"]
        wan0, wans = steps["wannier_nosoc"], steps["wannier_soc"]

        print(hr("-"))
        print(f"CASE: {case_dir}")
        print(f"  RELAX        : {relax_dir.name if relax_dir else '(missing)'} -> {_status_line(relax_dir, ['CONTCAR','vasp.out','OUTCAR'])}")

        if scf0:
            print(f"  SCF (no SOC) : {scf0.name} -> {_status_line(scf0, ['CHGCAR','WAVECAR','vasp.out','OUTCAR'])}")
        if scfs:
            print(f"  SCF (SOC)    : {scfs.name} -> {_status_line(scfs, ['CHGCAR','WAVECAR','vasp.out','OUTCAR'])}")

        if dos0:
            print(f"  DOS (no SOC) : {dos0.name} -> {_status_line(dos0, ['DOSCAR','vasp.out','OUTCAR'])}")
        if doss:
            print(f"  DOS (SOC)    : {doss.name} -> {_status_line(doss, ['DOSCAR','vasp.out','OUTCAR'])}")

        if band0:
            extra = _band_extra(band0)
            print(f"  BAND (no SOC): {band0.name} -> {_status_line(band0, ['EIGENVAL','vasp.out','OUTCAR'])}{extra}")
        if bands:
            extra = _band_extra(bands)
            print(f"  BAND (SOC)   : {bands.name} -> {_status_line(bands, ['EIGENVAL','vasp.out','OUTCAR'])}{extra}")

        if opt0:
            print(f"  OPTICS(noSOC): {opt0.name} -> {_status_line(opt0, ['vasprun.xml','vasp.out','OUTCAR'])}")
        if opts:
            print(f"  OPTICS(SOC)  : {opts.name} -> {_status_line(opts, ['vasprun.xml','vasp.out','OUTCAR'])}")
        if wan0:
            print(f"  WANNIER(noSOC): {wan0.name} -> {_status_line(wan0, ['wannier90.amn','wannier90.mmn','vasp.out','OUTCAR'])}")
        if wans:
            print(f"  WANNIER(SOC) : {wans.name} -> {_status_line(wans, ['wannier90.amn','wannier90.mmn','vasp.out','OUTCAR'])}")

        print(hr("-"))
        print("1) Prepare SCF from RELAX (copy CONTCAR -> SCF*/POSCAR, POTCAR)")
        print("2) Prepare post-SCF steps from SCF (copy CHGCAR/WAVECAR to DOS/BAND/OPTICS/WANNIER)")
        print("3) Run a step (RELAX/SCF/DOS/BAND/OPTICS/WANNIER)")
        print("4) Launch VASPKIT in a step folder")
        print("5) Plot with py4vasp (DOS/BAND/Dielectric) -> .html in folder")
        print("6) Extend workflow (create missing SCF/DOS/BAND/OPTICS step folders)")
        print("7) Run generated workflow helper scripts (run_everything/run_wannier/VASPKIT prep)")
        print("0) Back to main menu")
        ch = ask("Choice", "0").strip().lower()

        if ch in ("0", "b", "back", "q", "quit"):
            return

        if ch == "1":
            if not relax_dir:
                print("Missing RELAX step directory.")
                continue
            cont = relax_dir / "CONTCAR"
            if not cont.exists():
                print("RELAX/CONTCAR not found. Run RELAX first (or supply CONTCAR manually).")
                continue

            # choose target SCF step(s)
            targets: List[Tuple[str, List[Path], str]] = []
            if scf0:
                targets.append(("Prepare SCF (no SOC)", [scf0], "Copy CONTCAR -> 02_scf/POSCAR"))
            if scfs:
                targets.append(("Prepare SCF (SOC)", [scfs], "Copy CONTCAR -> 02_scf_soc/POSCAR"))
            if scf0 and scfs:
                targets.insert(0, ("Prepare BOTH SCFs", [scf0, scfs], "Copy CONTCAR into both pipelines"))

            if not targets:
                print("No SCF step directories exist. Use option 6 to create SCF folders first.")
                continue

            sel = choose("Which SCF folder(s) to prepare?", [(a, b, c) for a, b, c in targets], default_index=0)
            dirs = sel if isinstance(sel, list) else [sel]  # type: ignore
            for d in dirs:
                _copy_with_confirm(cont, d / "POSCAR", label=f"{d.name} POSCAR")
                # copy POTCAR if present and missing
                if (relax_dir / "POTCAR").exists() and not (d / "POTCAR").exists():
                    _copy_with_confirm(relax_dir / "POTCAR", d / "POTCAR", label=f"{d.name} POTCAR")
            print("SCF preparation done.")

        elif ch == "2":
            # choose pipeline(s)
            which = _pick_pipeline("post-SCF preparation")
            todo: List[Tuple[Optional[Path], List[Optional[Path]], str]] = []

            def _add_pipeline(src: Optional[Path], targets: List[Optional[Path]], label: str) -> None:
                if not src:
                    return
                todo.append((src, targets, label))

            if which in ("nosoc", "both"):
                _add_pipeline(scf0, [dos0, band0, opt0, wan0], "no SOC")
            if which in ("soc", "both"):
                _add_pipeline(scfs, [doss, bands, opts, wans], "SOC")

            if not todo:
                print("No SCF folders exist. Use option 6 to create SCF folders first.")
                continue

            for src, targets, label in todo:
                assert src is not None
                if not (src / "CHGCAR").exists():
                    print(f"[{label}] {src.name}/CHGCAR not found. Run that SCF first.")
                    continue
                for td in [t for t in targets if t]:
                    _copy_with_confirm(src / "CHGCAR", td / "CHGCAR", label=f"{td.name} CHGCAR")
                    if (src / "WAVECAR").exists():
                        _copy_with_confirm(src / "WAVECAR", td / "WAVECAR", label=f"{td.name} WAVECAR")
                    if (src / "POSCAR").exists():
                        _copy_with_confirm(src / "POSCAR", td / "POSCAR", label=f"{td.name} POSCAR")
                    if (src / "POTCAR").exists() and not (td / "POTCAR").exists():
                        _copy_with_confirm(src / "POTCAR", td / "POTCAR", label=f"{td.name} POTCAR")
            print("Post-SCF targets prepared.")

        elif ch == "3":
            avail: List[Tuple[str, Path, str]] = []
            for p in [relax_dir, scf0, scfs, dos0, doss, band0, bands, opt0, opts, wan0, wans]:
                if p:
                    avail.append((p.name, p, ""))
            if not avail:
                print("No steps available.")
                continue
            sel = choose("Select step folder to run", avail, default_index=0)
            step_dir = sel if isinstance(sel, Path) else Path(sel)

            # Auto-check BAND/KPOINTS before running any band folder
            if band0 and step_dir.resolve() == band0.resolve():
                if not _auto_check_and_fix_band_kpoints(case_dir, band0, env):
                    continue
            if bands and step_dir.resolve() == bands.resolve():
                if not _auto_check_and_fix_band_kpoints(case_dir, bands, env):
                    continue

            # If SOC-SCF is written with ICHARG=1, it needs a CHGCAR as a starting guess.
            # We can automatically seed it from the no-SOC SCF if available.
            if scfs and step_dir.resolve() == scfs.resolve():
                incar = step_dir / "INCAR"
                ich = _incar_get_int_tag(incar, "ICHARG") if incar.exists() else None
                if ich == 1 and not (step_dir / "CHGCAR").exists():
                    if scf0 and (scf0 / "CHGCAR").exists():
                        if ask_yes_no("SOC SCF expects CHGCAR (ICHARG=1). Copy CHGCAR from 02_scf now?", True):
                            _copy_if_exists(scf0 / "CHGCAR", step_dir / "CHGCAR")
                            print("  Seeded SOC SCF with CHGCAR from no-SOC SCF.")
                    else:
                        print("WARNING: SOC SCF has ICHARG=1 but no 02_scf/CHGCAR was found to seed from.")

            _ensure_runsh(step_dir)
            print(f"Running in: {step_dir}")
            _run_in_dir(["bash", "run.sh"], cwd=step_dir, env=env)

            # After an SCF, automatically propagate CHGCAR/WAVECAR to post-SCF folders (DOS/BAND/OPTICS)
            try:
                if scf0 and step_dir.resolve() == scf0.resolve():
                    targets = [d for d in [dos0, band0, opt0, wan0] if d and d.exists()]
                    if targets and (step_dir / "CHGCAR").exists():
                        if ask_yes_no("SCF finished. Copy CHGCAR/WAVECAR into DOS/BAND/OPTICS/WANNIER folders now?", True):
                            for td in targets:
                                _copy_if_exists(step_dir / "CHGCAR", td / "CHGCAR")
                                if (step_dir / "WAVECAR").exists():
                                    _copy_if_exists(step_dir / "WAVECAR", td / "WAVECAR")
                            print("  Post-SCF folders updated with CHGCAR/WAVECAR.")
                if scfs and step_dir.resolve() == scfs.resolve():
                    targets = [d for d in [doss, bands, opts, wans] if d and d.exists()]
                    if targets and (step_dir / "CHGCAR").exists():
                        if ask_yes_no("SOC SCF finished. Copy CHGCAR/WAVECAR into SOC DOS/BAND/OPTICS/WANNIER folders now?", True):
                            for td in targets:
                                _copy_if_exists(step_dir / "CHGCAR", td / "CHGCAR")
                                if (step_dir / "WAVECAR").exists():
                                    _copy_if_exists(step_dir / "WAVECAR", td / "WAVECAR")
                            print("  SOC post-SCF folders updated with CHGCAR/WAVECAR.")
            except Exception:
                pass

            print("Done.")

        elif ch == "4":
            folders: List[Tuple[str, Path, str]] = []
            for p in [relax_dir, scf0, scfs, dos0, doss, band0, bands, opt0, opts, wan0, wans]:
                if p:
                    folders.append((p.name, p, ""))
            if not folders:
                print("No step folders available.")
                continue
            sel = choose("Select folder to run VASPKIT in", folders, default_index=0)
            wd = sel if isinstance(sel, Path) else Path(sel)
            exe = os.environ.get("VASPKIT", "vaspkit")

            print(hr("-"))
            print(f"Launching VASPKIT in: {wd}")
            # Band guidance
            for bdir in [band0, bands]:
                if bdir and wd.resolve() == bdir.resolve():
                    kp = wd / "KPOINTS"
                    if (not kp.exists()) or (not _kpoints_is_line_mode(kp)) or _kpoints_is_placeholder(kp):
                        _print_vaspkit_band_kpath_instructions(case_dir, wd, exe)
                    else:
                        print("Tip: BAND/KPOINTS already looks like a real line-mode k-path.")
            if dos0 and wd.resolve() == dos0.resolve():
                print("Tip: export TDOS/PDOS data via VASPKIT DOS analysis.")
            if doss and wd.resolve() == doss.resolve():
                print("Tip: export TDOS/PDOS (SOC) via VASPKIT DOS analysis.")
            if opt0 and wd.resolve() == opt0.resolve():
                print("Tip: analyze optical properties (dielectric/absorption/refraction) via VASPKIT.")
            if opts and wd.resolve() == opts.resolve():
                print("Tip: analyze optical properties (SOC) via VASPKIT.")
            print(hr("-"))

            _run_in_dir([exe], cwd=wd, env=env)

            # If this is a BAND folder, auto-promote VASPKIT outputs (KPATH.in -> KPOINTS, PRIMCELL.vasp -> POSCAR).
            for bdir in [band0, bands]:
                if bdir and wd.resolve() == bdir.resolve():
                    _promote_vaspkit_band_outputs(case_dir, wd)

        elif ch == "5":
            folders: List[Tuple[str, Path, str]] = []
            for p in [dos0, doss, band0, bands, opt0, opts, scf0, scfs]:
                if p:
                    folders.append((p.name, p, ""))
            if not folders:
                print("No folders available for plotting.")
                continue
            sel = choose("Select folder (requires vaspout.h5 for py4vasp)", folders, default_index=0)
            wd = sel if isinstance(sel, Path) else Path(sel)
            py4vasp_plot_in_dir(wd)

        elif ch == "6":
            _extend_workflow_interactive()
        elif ch == "7":
            _run_generated_workflow_helper_interactive()
        else:
            print("Unknown choice.")

def _prompt_encut_with_potcar(default_encut: int = 520) -> Tuple[int, Optional[Path]]:
    """
    Ask for POTCAR path (optional), try to infer ENCUT from ENMAX.
    Return chosen ENCUT and the POTCAR path (may not exist).
    """
    potcar_s = ask("Path to POTCAR (optional, used to suggest ENCUT)", "POTCAR").strip()
    potcar = Path(potcar_s).expanduser() if potcar_s else None
    sugg = None
    if potcar and potcar.exists():
        enmax = parse_potcar_enmax(potcar)
        if enmax:
            # 1.3×ENMAX is a common safe choice for relax/stress
            sugg = int(math.ceil(1.30 * float(enmax)))
    if sugg:
        encut = ask_int(f"ENCUT (suggested ~{sugg} eV from POTCAR ENMAX)", sugg, minv=100)
    else:
        encut = ask_int("ENCUT (eV)", default_encut, minv=100)
    return encut, potcar


def _prompt_kmesh(default: Tuple[int, int, int]) -> Tuple[int, int, int]:
    while True:
        s = ask("KPOINTS mesh (nk1 nk2 nk3)", f"{default[0]} {default[1]} {default[2]}").strip()
        parts = s.split()
        if len(parts) != 3:
            print("Please provide exactly three integers, e.g. '11 11 11'.")
            continue
        try:
            nk = tuple(int(x) for x in parts)  # type: ignore
            if nk[0] <= 0 or nk[1] <= 0 or nk[2] <= 0:
                raise ValueError
            return nk  # type: ignore
        except ValueError:
            print("Invalid mesh. Example: 11 11 11")


def _apply_mbj_state(s: IncarState, cmbj: Optional[float] = None) -> None:
    """Add VASP mBJ/meta-GGA tags to an INCAR state."""
    s.set("METAGGA", "MBJ", "Modified Becke-Johnson potential")
    s.set("LASPH", ".TRUE.", "Required/recommended for meta-GGA and accurate PAW aspherical terms")
    s.set("LMAXMIX", max(int(s.tags.get("LMAXMIX", 4) or 4), 4), "Mixer angular momentum for d/f/meta-GGA workflows")
    if cmbj is not None:
        s.set("CMBJ", float(cmbj), "Optional mBJ c parameter; omit for VASP default/automatic value")


def _build_step_incar_relax(
    system_kind: str,
    encut: int,
    ivdw: int,
    gga: Optional[str],
    isif: int,
    pstress_kb: Optional[float],
    ispin: int,
    magmom: Optional[str],
    ediff: float,
    ediffg: float,
    nsw: int,
    ibrion: int,
    potim: float,
    ismear: int,
    sigma: float,
    lreal: str,
    prec: str,
    addgrid: bool,
    lasph: bool,
    write_wav: bool,
    write_chg: bool,
    slab_ldipol: bool,
    slab_idipol: int,
    lmaxmix: Optional[int] = None,
    algo: Optional[str] = None,
    ncore: Optional[int] = None,
    kpar: Optional[int] = None,
) -> IncarState:
    s = IncarState()
    s.set("SYSTEM", f"{system_kind} relaxation (no SOC)", "Workflow step")
    s.merge(base_accuracy_state(encut, prec, lreal, addgrid, lasph))
    s.merge(xc_state(gga))
    s.merge(vdw_state(ivdw))
    s.merge(electronic_relax_state(ediff=ediff, nelm=90, nelmin=6, ismear=ismear, sigma=sigma))
    s.merge(algo_state(algo))
    s.merge(mixing_state(lmaxmix))
    s.merge(parallel_state(ncore, kpar))
    s.merge(relaxation_state(isif=isif, ibrion=ibrion, nsw=nsw, ediffg=ediffg, potim=potim))
    if pstress_kb is not None and system_kind == "bulk" and isif in (3, 7):
        s.merge(pressure_state(pstress_kb))
    s.merge(magnetism_collinear_state(ispin, magmom))
    if system_kind == "slab" and slab_ldipol:
        s.merge(dipole_slab_state(idipol=slab_idipol, ldipol=True, dipol=None))
    s.merge(io_state(lwave=write_wav, lcharg=write_chg, istart=0, icharg=2))
    return s


def _build_step_incar_scf(
    system_kind: str,
    encut: int,
    ivdw: int,
    gga: Optional[str],
    do_soc: bool,
    ediff: float,
    ismear: int,
    sigma: float,
    lreal: str,
    prec: str,
    addgrid: bool,
    lasph: bool,
    ispin: int,
    magmom_collinear: Optional[str],
    saxis: str,
    magmom_soc: Optional[str],
    isym_soc: int,
    lmaxmix: Optional[int],
    slab_ldipol: bool,
    slab_idipol: int,
    algo: Optional[str] = None,
    ncore: Optional[int] = None,
    kpar: Optional[int] = None,
    icharg: int = 2,
    istart: int = 0,
    lorbit_scf: Optional[int] = 11,
    use_mbj: bool = False,
    cmbj: Optional[float] = None,
) -> IncarState:
    s = IncarState()
    s.set("SYSTEM", f"{system_kind} SCF" + (" + MBJ" if use_mbj else "") + (" + SOC" if do_soc else ""), "Workflow step")
    s.merge(base_accuracy_state(encut, prec, lreal, addgrid, lasph))
    s.merge(xc_state(gga))
    s.merge(vdw_state(ivdw))
    if use_mbj:
        _apply_mbj_state(s, cmbj=cmbj)
    s.merge(static_state())
    s.merge(electronic_relax_state(ediff=ediff, nelm=90, nelmin=6, ismear=ismear, sigma=sigma))
    s.merge(algo_state(algo))
    s.merge(mixing_state(lmaxmix))
    s.merge(parallel_state(ncore, kpar))

    # Recommended: write orbital-projected outputs already in SCF (very small overhead)
    if lorbit_scf is not None and int(lorbit_scf) != 0:
        s.set("LORBIT", int(lorbit_scf), "Projected outputs already in SCF (PDOS-ready)")

    if system_kind == "slab" and slab_ldipol:
        s.merge(dipole_slab_state(idipol=slab_idipol, ldipol=True, dipol=None))

    if do_soc:
        s.merge(soc_noncollinear_state(
            saxis=saxis,
            magmom_vec=magmom_soc,
            isym=isym_soc,
            gga_compat_false=True,
            lmaxmix=lmaxmix,
        ))
        # With SOC/noncollinear, avoid ISPIN confusion
        s.delete("ISPIN")
        if magmom_soc:
            s.set("MAGMOM", magmom_soc, "Initial moments (3*NIONS)")
    else:
        s.merge(magnetism_collinear_state(ispin, magmom_collinear))

    # SCF should write both
    s.merge(io_state(lwave=True, lcharg=True, istart=int(istart), icharg=int(icharg)))
    if int(icharg) == 1:
        s.comments["ICHARG"] = "Reads initial charge from CHGCAR (recommended to seed SOC-SCF from no-SOC CHGCAR)."
    return s


def _build_step_incar_dos(
    system_kind: str,
    encut: int,
    ivdw: int,
    gga: Optional[str],
    do_soc: bool,
    ediff: float,
    ismear: int,
    sigma: float,
    nedos: int,
    emin: Optional[float],
    emax: Optional[float],
    lorbit: int,
    lreal: str,
    prec: str,
    addgrid: bool,
    lasph: bool,
    saxis: str,
    magmom_soc: Optional[str],
    isym_soc: int,
    lmaxmix: Optional[int],
    ispin: int,
    magmom_collinear: Optional[str],
    slab_ldipol: bool,
    slab_idipol: int,
    algo: Optional[str] = None,
    ncore: Optional[int] = None,
    kpar: Optional[int] = None,
    use_mbj: bool = False,
    cmbj: Optional[float] = None,
) -> IncarState:
    s = IncarState()
    s.set("SYSTEM", f"{system_kind} DOS" + (" + MBJ" if use_mbj else "") + (" + SOC" if do_soc else ""), "Workflow step")
    s.merge(base_accuracy_state(encut, prec, lreal, addgrid, lasph))
    s.merge(xc_state(gga))
    s.merge(vdw_state(ivdw))
    if use_mbj:
        _apply_mbj_state(s, cmbj=cmbj)
    s.merge(static_state())
    s.merge(io_state(lwave=False, lcharg=False, istart=1, icharg=11))
    s.merge(electronic_relax_state(ediff=ediff, nelm=90, nelmin=6, ismear=ismear, sigma=sigma))
    s.merge(algo_state(algo))
    s.merge(mixing_state(lmaxmix))
    s.merge(parallel_state(ncore, kpar))
    s.merge(dos_state(nedos=int(nedos), emin=emin, emax=emax, lorbit=int(lorbit)))

    if system_kind == "slab" and slab_ldipol:
        s.merge(dipole_slab_state(idipol=slab_idipol, ldipol=True, dipol=None))

    if do_soc:
        s.merge(soc_noncollinear_state(
            saxis=saxis,
            magmom_vec=magmom_soc,
            isym=isym_soc,
            gga_compat_false=True,
            lmaxmix=lmaxmix,
        ))
        s.delete("ISPIN")
        if magmom_soc:
            s.set("MAGMOM", magmom_soc, "Initial moments (3*NIONS)")
    else:
        s.merge(magnetism_collinear_state(ispin, magmom_collinear))

    # IMPORTANT: needs CHGCAR from SCF; WAVECAR optional
    s.comments["ICHARG"] = "Non-SCF DOS: copy CHGCAR (and optionally WAVECAR) from the SCF step."
    return s


def _build_step_incar_band(
    system_kind: str,
    encut: int,
    ivdw: int,
    gga: Optional[str],
    do_soc: bool,
    ediff: float,
    ismear: int,
    sigma: float,
    nedos: int,
    nbands: Optional[int],
    lorbit: int,
    lreal: str,
    prec: str,
    addgrid: bool,
    lasph: bool,
    saxis: str,
    magmom_soc: Optional[str],
    isym_soc: int,
    lmaxmix: Optional[int],
    ispin: int,
    magmom_collinear: Optional[str],
    slab_ldipol: bool,
    slab_idipol: int,
    algo: Optional[str] = None,
    ncore: Optional[int] = None,
    kpar: Optional[int] = None,
    use_mbj: bool = False,
    cmbj: Optional[float] = None,
) -> IncarState:
    s = IncarState()
    s.set("SYSTEM", f"{system_kind} BANDS" + (" + MBJ" if use_mbj else "") + (" + SOC" if do_soc else ""), "Workflow step")
    s.merge(base_accuracy_state(encut, prec, lreal, addgrid, lasph))
    s.merge(xc_state(gga))
    s.merge(vdw_state(ivdw))
    if use_mbj:
        _apply_mbj_state(s, cmbj=cmbj)
    s.merge(static_state())
    s.merge(io_state(lwave=False, lcharg=False, istart=1, icharg=11))
    s.merge(electronic_relax_state(ediff=ediff, nelm=90, nelmin=6, ismear=ismear, sigma=sigma))
    s.merge(algo_state(algo))
    s.merge(mixing_state(lmaxmix))
    s.merge(parallel_state(ncore, kpar))

    # NBANDS is critical for band structures (you usually want a lot of empty conduction bands).
    if nbands is not None and int(nbands) > 0:
        s.set("NBANDS", int(nbands), "Total bands; include enough empty bands to see the conduction region")

    # Keep NEDOS/LORBIT consistent (NEDOS is ignored for BANDS, but harmless; LORBIT enables PROCAR projections).
    s.merge(dos_state(nedos=int(nedos), emin=None, emax=None, lorbit=int(lorbit)))

    if system_kind == "slab" and slab_ldipol:
        s.merge(dipole_slab_state(idipol=slab_idipol, ldipol=True, dipol=None))

    if do_soc:
        s.merge(soc_noncollinear_state(
            saxis=saxis,
            magmom_vec=magmom_soc,
            isym=isym_soc,
            gga_compat_false=True,
            lmaxmix=lmaxmix,
        ))
        s.delete("ISPIN")
        if magmom_soc:
            s.set("MAGMOM", magmom_soc, "Initial moments (3*NIONS)")
    else:
        s.merge(magnetism_collinear_state(ispin, magmom_collinear))

    s.comments["ICHARG"] = "Non-SCF band run: provide a line-mode KPOINTS path (e.g. from VASPKIT). Needs CHGCAR from SCF."
    return s



def _build_step_incar_optics(
    system_kind: str,
    encut: int,
    ivdw: int,
    gga: Optional[str],
    do_soc: bool,
    ediff: float,
    ismear: int,
    sigma: float,
    nbands: Optional[int],
    cshift: float,
    nedos: int,
    lreal: str,
    prec: str,
    addgrid: bool,
    lasph: bool,
    saxis: str,
    magmom_soc: Optional[str],
    isym_soc: int,
    lmaxmix: Optional[int],
    ispin: int,
    magmom_collinear: Optional[str],
    slab_ldipol: bool,
    slab_idipol: int,
    algo: Optional[str] = None,
    ncore: Optional[int] = None,
    kpar: Optional[int] = None,
    use_mbj: bool = False,
    cmbj: Optional[float] = None,
) -> IncarState:
    s = IncarState()
    s.set("SYSTEM", f"{system_kind} OPTICS" + (" + MBJ" if use_mbj else "") + (" + SOC" if do_soc else ""), "Workflow step")
    s.merge(base_accuracy_state(encut, prec, lreal, addgrid, lasph))
    s.merge(xc_state(gga))
    s.merge(vdw_state(ivdw))
    if use_mbj:
        _apply_mbj_state(s, cmbj=cmbj)
    s.merge(static_state())

    # Optics is commonly run as a non-SCF step on top of the converged SCF charge density.
    # Copy CHGCAR (and optionally WAVECAR) from the SCF step.
    s.merge(io_state(lwave=False, lcharg=False, istart=1, icharg=11))
    s.merge(electronic_relax_state(ediff=ediff, nelm=90, nelmin=6, ismear=ismear, sigma=sigma))
    s.merge(algo_state(algo))
    s.merge(mixing_state(lmaxmix))
    s.merge(parallel_state(ncore, kpar))

    # Optical properties (frequency-dependent dielectric function)
    s.set("LOPTICS", True, "Frequency-dependent dielectric function / optical spectra")
    s.set("CSHIFT", cshift, "Smearing (eV) for the optical spectrum")
    if nedos and nedos > 0:
        s.set("NEDOS", int(nedos), "Energy grid density (also used by optics output)")

    # For optics you MUST have enough empty bands; set NBANDS explicitly if you know it.
    if nbands is not None and nbands > 0:
        s.set("NBANDS", int(nbands), "Total bands; include sufficient unoccupied states for optics")

    if system_kind == "slab" and slab_ldipol:
        s.merge(dipole_slab_state(idipol=slab_idipol, ldipol=True, dipol=None))

    if do_soc:
        s.merge(soc_noncollinear_state(
            saxis=saxis,
            magmom_vec=magmom_soc,
            isym=isym_soc,
            gga_compat_false=True,
            lmaxmix=lmaxmix,
        ))
        s.delete("ISPIN")
        if magmom_soc:
            s.set("MAGMOM", magmom_soc, "Initial moments (3*NIONS)")
    else:
        s.merge(magnetism_collinear_state(ispin, magmom_collinear))

    s.comments["ICHARG"] = "Optics: run as non-SCF (ICHARG=11) using CHGCAR from SCF; increase NBANDS for enough empty states."
    return s



def workflow_wizard_generalized() -> Optional[Path]:
    """
    Generalized multi-step workflow wizard (bulk/slab; pressure series; SOC only in electronic steps).

    Key features requested:
      - Ask which calculations you actually want (RELAX / SCF / DOS / BAND / OPTICS)
      - Ask ONLY the parameters needed for the selected calculations
      - Support: electronic steps without SOC, with SOC, or BOTH pipelines in one workflow
      - Always keep relaxation as non-SOC (recommended), unless you later choose otherwise manually

    Returns:
      - Path to the workflow root directory (so the caller can immediately launch the runner),
        or None on error/cancel.
    """
    print(hr("="))
    print("Generalized multi-step workflow wizard (bulk/slab + pressure series)")
    print("Generates folders + INCAR/KPOINTS/run.sh for the steps you choose.")
    print("You can later extend an existing workflow (add DOS/BAND/OPTICS, add SOC pipeline, etc.)")
    print("via the workflow runner 'Extend workflow' option.")
    print(hr("="))

    mode = choose(
        "What do you want to build?",
        [
            ("Bulk workflow (3D periodic)", "bulk", "Hydrostatic pressure via PSTRESS is meaningful."),
            ("Slab/surface workflow (vacuum)", "slab", "Use ions-only relaxation (ISIF=2); consider dipole correction."),
            ("Both bulk + slab", "both", "Generates two workflows under separate folders."),
        ],
        default_index=0,
    )

    project = ask("Project name (folder prefix)", "my_project").strip() or "my_project"
    out_root = Path(ask("Output directory (workflow root)", project)).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # -----------------------------
    # Step selection (ONLY ask what you want)
    # -----------------------------
    print(hr("-"))
    print("Select which steps you want to GENERATE now.")
    print("You can generate only RELAX now, then later add SCF/DOS/BAND/OPTICS using 'Extend workflow'.")
    print(hr("-"))

    do_relax = ask_yes_no("Generate RELAX step? (geometry optimization / ionic relaxation)", True)
    do_scf = ask_yes_no("Generate SCF step? (static; writes CHGCAR/WAVECAR)", True)
    do_dos = ask_yes_no("Generate DOS step? (ICHARG=11; needs CHGCAR from SCF)", True)
    do_band = ask_yes_no("Generate BAND step? (ICHARG=11; needs CHGCAR + line-mode KPOINTS)", True)
    do_optics = ask_yes_no("Generate OPTICS step? (LOPTICS; needs CHGCAR + many empty bands)", False)
    do_wannier = ask_yes_no("Generate WANNIER step? (VASP -> wannier90; needs SCF WAVECAR/CHGCAR)", False)

    if (do_dos or do_band or do_optics or do_wannier) and not do_scf:
        print("NOTE: DOS/BAND/OPTICS/WANNIER require SCF (CHGCAR/WAVECAR). Enabling SCF step generation.")
        do_scf = True

    need_electronic = do_scf or do_dos or do_band or do_optics or do_wannier

    # Electronic pipeline mode (SOC only in electronic steps)
    gen_nosoc = False
    gen_soc = False
    if need_electronic:
        elec_mode = choose(
            "Electronic steps SOC mode (RELAX remains non-SOC)",
            [
                ("SOC only (recommended for heavy elements)", "soc", "Generates 02_scf_soc / 03_dos_soc / 04_band_soc / 05_optics_soc"),
                ("No SOC only", "nosoc", "Generates 02_scf / 03_dos / 04_band / 05_optics"),
                ("Both (generate NO-SOC + SOC pipelines)", "both", "Creates both sets of electronic step folders."),
            ],
            default_index=0,
        )
        gen_soc = elec_mode in ("soc", "both")
        gen_nosoc = elec_mode in ("nosoc", "both")
    else:
        print("Electronic steps were not selected; skipping SOC settings.")
        gen_nosoc = gen_soc = False

    mbj_mode = "pbe"
    use_mbj_any = False
    cmbj_value: Optional[float] = None
    pipeline_specs: List[Dict[str, Any]] = []
    if need_electronic:
        mbj_mode = choose(
            "Exchange/potential pipeline",
            [
                ("PBE only", "pbe", "Standard PBE workflow."),
                ("PBE + MBJ only", "mbj", "Use METAGGA=MBJ for SCF/DOS/BAND/WANNIER folders."),
                ("Both PBE and PBE + MBJ", "both", "Generate separate PBE and MBJ folders for comparison."),
            ],
            default_index=0,
        )
        use_mbj_any = mbj_mode in ("mbj", "both")
        if use_mbj_any and ask_yes_no("Set CMBJ manually? (usually leave VASP default/automatic)", False):
            cmbj_value = ask_float("CMBJ", 1.0)

        use_legacy_names = (mbj_mode == "pbe")
        bases: List[Tuple[str, bool]] = []
        if mbj_mode in ("pbe", "both"):
            bases.append(("pbe", False))
        if mbj_mode in ("mbj", "both"):
            bases.append(("pbe_mbj", True))
        for base_name, base_is_mbj in bases:
            if gen_nosoc:
                suffix = "" if use_legacy_names and base_name == "pbe" else base_name
                pipeline_specs.append({"suffix": suffix, "label": base_name, "soc": False, "mbj": base_is_mbj})
            if gen_soc:
                suffix = "soc" if use_legacy_names and base_name == "pbe" else f"{base_name}_soc"
                pipeline_specs.append({"suffix": suffix, "label": f"{base_name}_soc", "soc": True, "mbj": base_is_mbj})

    # -----------------------------
    # Pressure series
    # -----------------------------
    pressures_gpa: List[float] = [0.0]
    if mode in ("bulk", "both"):
        if ask_yes_no("Bulk: generate a pressure series (P0, P2, P4, ...)?", False):
            p_list = ask("Pressures in GPa (comma/space separated)", "0 2 4").replace(",", " ").split()
            try:
                pressures_gpa = [float(x) for x in p_list]
                if not pressures_gpa:
                    pressures_gpa = [0.0]
            except ValueError:
                print("Invalid pressure list; using [0].")
                pressures_gpa = [0.0]

            print("Bulk note:")
            print("  - Pressure is applied via PSTRESS (kB) in VC-relax (ISIF=3/7).")
            print("  - 1 GPa = 10 kB. (So 2 GPa → PSTRESS=20)")
    if mode in ("slab", "both"):
        if pressures_gpa != [0.0]:
            print("Slab note (important):")
            print("  - A slab with vacuum cannot be meaningfully put under hydrostatic PSTRESS.")
            print("  - Standard approach: build slabs using bulk in-plane lattice at each pressure, then relax ions only (ISIF=2).")

    # -----------------------------
    # Global/common settings (ask once; used for whichever steps you generate)
    # -----------------------------
    print(hr("-"))
    encut, potcar_path = _prompt_encut_with_potcar(default_encut=520)

    prec = choose("PREC", [("Accurate", "Accurate", "Recommended for production"), ("Normal", "Normal", "Faster/looser")], default_index=0)
    lreal = choose("LREAL", [(".FALSE.", ".FALSE.", "More accurate; recommended"), ("Auto", "Auto", "May be faster for large cells")], default_index=0)
    addgrid = ask_yes_no("ADDGRID = .TRUE.? (improves GGA convergence; recommended)", True)
    lasph = ask_yes_no("LASPH = .TRUE.? (more accurate energies esp. PAW; recommended)", True)

    gga = ask("GGA (leave blank for default PBE)", "").strip() or None
    ivdw = ask_int("IVDW (vdW correction; 0=off, 12=D3(BJ), 11=D3(no damping), ...)", 12, minv=0, maxv=15)


    # -----------------------------
    # Recommended stability/performance tags (optional)
    # -----------------------------
    print(hr("-"))
    elements = _infer_elements_for_recommendations(Path('.'), potcar_path)
    if elements:
        print(f"Detected elements for heuristics: {', '.join(elements)}")
    else:
        print("Could not infer elements from POSCAR/POTCAR (LMAXMIX recommendation will be generic).")

    lmaxmix_suggest = _suggest_lmaxmix(elements) if elements else 4
    default_set_lmaxmix = (lasph or (lmaxmix_suggest >= 4))
    print("LMAXMIX recommendation (rule-of-thumb): sp -> 2, d -> 4, f/heavy -> 6")
    if ask_yes_no(f"Write LMAXMIX tag? (recommended: {lmaxmix_suggest})", default_set_lmaxmix):
        lmaxmix = ask_int("LMAXMIX", lmaxmix_suggest, minv=2, maxv=6)
    else:
        lmaxmix = None

    algo = choose(
        "ALGO (electronic minimization algorithm)",
        [
            ("Normal (robust default)", "Normal", "Recommended for most calculations"),
            ("Fast (often faster; can be less stable)", "Fast", "Try if SCF is easy and you want speed"),
            ("Unset (let VASP choose)", None, "Do not write ALGO tag"),
        ],
        default_index=0,
    )

    print(hr("-"))
    use_para_tags = ask_yes_no("Write parallelization tags NCORE/KPAR into INCAR?", True)
    if use_para_tags:
        nprocs_hint = ask_int("MPI ranks you plan to use (for suggestions)", 8, minv=1)
        ncore_suggest = _suggest_ncore(nprocs_hint)
        ncore = ask_int(f"NCORE (suggested {ncore_suggest}; must divide NPROCS)", ncore_suggest, minv=1)
        kpar_suggest = 2 if (nprocs_hint >= 8 and nprocs_hint % 2 == 0) else 1
        kpar = ask_int(f"KPAR (suggested {kpar_suggest}; requires enough k-points)", kpar_suggest, minv=1)

        # lightweight sanity checks (won't stop the run, but warns early)
        if nprocs_hint % kpar != 0:
            print(f"WARNING: NPROCS={nprocs_hint} is not divisible by KPAR={kpar}. Consider KPAR=1,2,4,...")
        if (nprocs_hint // max(1, kpar)) % ncore != 0:
            print(f"WARNING: (NPROCS/KPAR)={nprocs_hint // max(1, kpar)} is not divisible by NCORE={ncore}.")
    else:
        nprocs_hint = None
        ncore = None
        kpar = None

    # -----------------------------
    # Occupations / smearing recommendations (step-specific)
    # -----------------------------
    print(hr("-"))
    occ_kind = choose(
        "What best describes your system (for smearing defaults)?",
        [
            ("Semiconductor / insulator", "insulator", "ISMEAR=0 for relax/SCF; DOS often uses ISMEAR=-5"),
            ("Metal", "metal", "ISMEAR=1 or 2 for relax/SCF"),
        ],
        default_index=0,
    )

    # helper: defaults depending on occ_kind
    def _defaults_smearing(kind: str, step: str) -> Tuple[int, float]:
        if kind == "metal":
            if step in ("relax", "scf"):
                return (1, 0.2)
            if step in ("dos",):
                return (-5, 0.05)
            if step in ("band",):
                return (1, 0.2)
            if step in ("optics",):
                return (1, 0.2)
        # semiconductor default
        if step in ("relax", "scf", "band", "optics"):
            return (0, 0.05)
        if step == "dos":
            return (-5, 0.05)
        return (0, 0.05)

    def _prompt_smearing(step_label: str, default_pair: Tuple[int, float]) -> Tuple[int, float]:
        print(hr("-"))
        print(f"{step_label} smearing settings")

        # Quick recommendations (you can still choose any option from the menu)
        u = step_label.strip().upper()
        if occ_kind == "metal":
            if u in ("RELAX", "SCF"):
                print("  Recommendation (metals): ISMEAR=1 (Methfessel-Paxton) with SIGMA≈0.2 eV.")
                print("  Alternative: ISMEAR=-1 (Fermi-Dirac) with a suitable SIGMA.")
            else:
                print("  Tip (metals): For DOS/BANDS/OPTICS you can use ISMEAR=-1 (Fermi-Dirac)")
                print("  or a dense tetrahedron mesh (ISMEAR=-5) if well converged.")
        elif occ_kind == "insulator":
            if u == "DOS":
                print("  Recommendation (insulators): ISMEAR=-5 (tetrahedron+Blöchl). Use a Γ-centered mesh.")
            else:
                print("  Recommendation (insulators): ISMEAR=0 (Gaussian) with SIGMA≈0.05 eV.")
        else:
            print("  Safe default (unknown): ISMEAR=0 (Gaussian) with SIGMA≈0.05 eV.")
            print("  If your system is metallic, consider ISMEAR=1 and SIGMA≈0.2 eV.")

        ismear = choose_ismear(f"ISMEAR for {step_label} (recommended {default_pair[0]})", default_pair[0])

        # SIGMA is not used for the pure tetrahedron methods (-4/-5), but we keep it for consistency.
        sigma = choose_sigma(f"SIGMA for {step_label} (eV) (recommended {default_pair[1]:g})", default_pair[1])
        return ismear, sigma

    # -----------------------------
    # Relaxation settings (ONLY if RELAX selected)
    # -----------------------------
    isif_bulk = 3
    isif_slab = 2
    nsw_bulk = 120
    nsw_slab = 150
    ibrion = 2
    potim = 0.5
    ediff_relax = 1e-6
    ediffg = -1e-2
    ismear_relax, sigma_relax = _defaults_smearing(occ_kind, "relax")

    if do_relax:
        print(hr("-"))
        print("RELAX settings")
        ibrion = choose("IBRION (ionic optimizer)", [("2 (CG)", 2, "Robust"), ("1 (quasi-Newton)", 1, "Often fast"), ("3 (damped MD)", 3, "Sometimes stabilizes tricky relaxations")], default_index=0)
        potim = ask_float("POTIM", 0.5)
        ediff_relax = ask_float("EDIFF (electronic; relax)", 1e-6)
        ediffg = ask_float("EDIFFG (ionic; negative = force criterion eV/Å)", -1e-2)

        if mode in ("bulk", "both"):
            print("Bulk ISIF (relaxation degrees of freedom). Common choices:")
            print("  ISIF=2: relax ions only (fixed cell)")
            print("  ISIF=3: relax ions + cell shape + volume (VC-relax)  [recommended for bulk]")
            print("  ISIF=7: relax ions + volume (keep cell shape) (sometimes used)")
            isif_bulk = ask_int("Bulk ISIF (enter the VALUE, not the menu index)", 3, minv=0, maxv=7)
            nsw_bulk = ask_int("Bulk NSW", 120, minv=0)
        if mode in ("slab", "both"):
            isif_slab = 2  # recommended
            if ask_yes_no("Slab: keep ISIF=2 (ions only)? (recommended)", True) is False:
                isif_slab = ask_int("Slab ISIF", 2, minv=0, maxv=7)
            nsw_slab = ask_int("Slab NSW", 150, minv=0)

        ismear_relax, sigma_relax = _prompt_smearing("RELAX", _defaults_smearing(occ_kind, "relax"))

    # -----------------------------
    # SCF settings (ONLY if SCF selected)
    # -----------------------------
    ediff_scf = 1e-7
    ismear_scf, sigma_scf = _defaults_smearing(occ_kind, "scf")
    if do_scf:
        ediff_scf = ask_float("EDIFF (SCF)", 1e-7)
        ismear_scf, sigma_scf = _prompt_smearing("SCF", _defaults_smearing(occ_kind, "scf"))

    # -----------------------------
    # DOS settings (ONLY if DOS selected)
    # -----------------------------
    ediff_dos = 1e-7
    ismear_dos, sigma_dos = _defaults_smearing(occ_kind, "dos")
    # SOC DOS often needs safer smearing on some VASP builds (tetrahedron -5 can be problematic)
    ismear_dos_soc, sigma_dos_soc = ismear_dos, sigma_dos
    nedos = 2000
    lorbit = 11
    dos_emin: Optional[float] = None
    dos_emax: Optional[float] = None

    if do_dos:
        ediff_dos = ask_float("EDIFF (DOS)", ediff_scf)
        ismear_dos, sigma_dos = _prompt_smearing("DOS", _defaults_smearing(occ_kind, "dos"))
        nedos = ask_int("NEDOS", 2000, minv=100)
        lorbit = ask_int("LORBIT", 11, minv=0, maxv=14)

        if ask_yes_no("Set DOS energy window (EMIN/EMAX) for cleaner plots?", True):
            dos_emin = ask_float("EMIN (eV)", -10.0)
            dos_emax = ask_float("EMAX (eV)", 15.0)

        # SOC-only override if SOC pipeline is being generated
        ismear_dos_soc, sigma_dos_soc = ismear_dos, sigma_dos
        if gen_soc:
            print(hr("-"))
            print("SOC DOS compatibility note:")
            print("  - ISMEAR=-5 (tetrahedron + Blöchl) can fail or be unsupported in some VASP noncollinear/SOC builds.")
            print("  - A robust default for SOC DOS is ISMEAR=0 (Gaussian) with small SIGMA.")
            if ask_yes_no("For SOC DOS: force SOC-safe smearing (ISMEAR=0)?", True):
                ismear_dos_soc = 0
                sigma_dos_soc = ask_float("SIGMA for SOC DOS (eV)", 0.05)

    # -----------------------------
    # BAND settings (ONLY if BAND selected)
    # -----------------------------
    ediff_band = 1e-7
    ismear_band, sigma_band = _defaults_smearing(occ_kind, "band")
    # Keep NEDOS consistent across DOS/BAND (even though VASP ignores it during band runs)
    nedos_band = nedos

    if do_band:
        ediff_band = ask_float("EDIFF (BAND)", ediff_scf)
        ismear_band, sigma_band = _prompt_smearing("BAND", _defaults_smearing(occ_kind, "band"))
        # reuse LORBIT from DOS if DOS selected; else ask once
        if not do_dos:
            lorbit = ask_int("LORBIT (for PROCAR output)", 11, minv=0, maxv=14)
        if not do_dos:
            nedos_band = ask_int("NEDOS (BAND placeholder; ignored but keep consistent)", 2000, minv=100)

    # -----------------------------
    # OPTICS settings (ONLY if OPTICS selected)
    # -----------------------------
    ediff_opt = 1e-7
    ismear_opt, sigma_opt = _defaults_smearing(occ_kind, "optics")
    cshift_opt = 0.1
    nedos_opt = 2000

    if do_optics:
        ediff_opt = ask_float("EDIFF (OPTICS)", ediff_scf)
        ismear_opt, sigma_opt = _prompt_smearing("OPTICS", _defaults_smearing(occ_kind, "optics"))
        cshift_opt = ask_float("CSHIFT (eV)", 0.1)
        nedos_opt = ask_int("NEDOS (optics grid)", 2000, minv=100)

    # -----------------------------
    # NBANDS (important for BAND/OPTICS)
    # -----------------------------
    nbands_band_nosoc: Optional[int] = None
    nbands_band_soc: Optional[int] = None
    nbands_opt_nosoc: Optional[int] = None
    nbands_opt_soc: Optional[int] = None

    if do_band or do_optics:
        print(hr("-"))
        print("NBANDS (number of bands / Kohn-Sham states)")
        print("  Why: For band structures and optics you typically want *extra empty bands* above EF.")
        print("  Tip: This wizard can estimate valence electrons from POSCAR+POTCAR (ZVAL) and recommend NBANDS.")

        nb_mode = choose(
            "NBANDS mode",
            [
                ("Auto NBANDS from POSCAR+POTCAR (recommended)", "auto", "Uses POTCAR ZVAL + POSCAR counts"),
                ("Manual NBANDS", "manual", "You type NBANDS explicitly"),
                ("Do not write NBANDS (let VASP choose)", "none", "VASP picks a minimal+small buffer automatically"),
            ],
            default_index=0,
        )

        # Try to locate POSCAR/POTCAR in current directory (needed for Auto)
        nelect: Optional[float] = None
        poscar_guess = Path("POSCAR")
        potcar_guess: Optional[Path] = None
        if potcar_path:
            potcar_guess = Path(str(potcar_path)).expanduser()
        if not potcar_guess or not potcar_guess.exists():
            if Path("POTCAR").exists():
                potcar_guess = Path("POTCAR")

        if nb_mode == "auto":
            if poscar_guess.exists() and potcar_guess and potcar_guess.exists():
                nelect = _estimate_valence_electrons_from_poscar_potcar(poscar_guess, potcar_guess)
            if nelect is None:
                print("WARNING: Auto NBANDS needs POSCAR + POTCAR in the current directory.")
                print("         Switching to Manual NBANDS.")
                nb_mode = "manual"
            else:
                occ_nosoc = int(math.ceil(nelect / 2.0))
                occ_soc = int(math.ceil(nelect))
                print(f"Estimated total valence electrons (from POTCAR ZVAL): {nelect:.2f}")
                print(f"Minimum occupied bands: no-SOC≈{occ_nosoc}, SOC≈{occ_soc}")

                auto_band_nosoc = _recommend_nbands(nelect, soc=False, purpose="band")
                auto_band_soc = _recommend_nbands(nelect, soc=True, purpose="band")
                auto_opt_nosoc = _recommend_nbands(nelect, soc=False, purpose="optics")
                auto_opt_soc = _recommend_nbands(nelect, soc=True, purpose="optics")

                if do_band:
                    if gen_nosoc:
                        nbands_band_nosoc = ask_int(f"NBANDS for BANDS (no-SOC) [auto={auto_band_nosoc}]", auto_band_nosoc, minv=0)
                    if gen_soc:
                        nbands_band_soc = ask_int(f"NBANDS for BANDS (SOC) [auto={auto_band_soc}]", auto_band_soc, minv=0)
                if do_optics:
                    if gen_nosoc:
                        nbands_opt_nosoc = ask_int(f"NBANDS for OPTICS (no-SOC) [auto={auto_opt_nosoc}]", auto_opt_nosoc, minv=0)
                    if gen_soc:
                        nbands_opt_soc = ask_int(f"NBANDS for OPTICS (SOC) [auto={auto_opt_soc}]", auto_opt_soc, minv=0)

        if nb_mode == "manual":
            print("Manual NBANDS: choose a value large enough to include conduction bands. Use 0 to skip writing NBANDS.")
            if do_band:
                if gen_nosoc:
                    nbands_band_nosoc = ask_int("NBANDS for BANDS (no-SOC)", 0, minv=0)
                if gen_soc:
                    nbands_band_soc = ask_int("NBANDS for BANDS (SOC)", 0, minv=0)
            if do_optics:
                if gen_nosoc:
                    nbands_opt_nosoc = ask_int("NBANDS for OPTICS (no-SOC)", 0, minv=0)
                if gen_soc:
                    nbands_opt_soc = ask_int("NBANDS for OPTICS (SOC)", 0, minv=0)

        if nb_mode == "none":
            nbands_band_nosoc = nbands_band_soc = None
            nbands_opt_nosoc = nbands_opt_soc = None

        # Convert "0" to None (don't write NBANDS)
        if nbands_band_nosoc is not None and int(nbands_band_nosoc) <= 0:
            nbands_band_nosoc = None
        if nbands_band_soc is not None and int(nbands_band_soc) <= 0:
            nbands_band_soc = None
        if nbands_opt_nosoc is not None and int(nbands_opt_nosoc) <= 0:
            nbands_opt_nosoc = None
        if nbands_opt_soc is not None and int(nbands_opt_soc) <= 0:
            nbands_opt_soc = None

    # -----------------------------
    # Wannier settings (ONLY if WANNIER selected)
    # -----------------------------
    wannier_num_wann = 40
    wannier_projections = "random"
    wannier_dis_win = "-8 8"
    wannier_dis_froz = "-2 2"
    wannier90_exe = "wannier90.x"
    postw90_exe = "postw90.x"
    if do_wannier:
        print(hr("-"))
        print("WANNIER settings")
        print("VASP step writes AMN/MMN using LWANNIER90/LWRITE_MMN_AMN; then run run_wannier90.sh.")
        if elements:
            default_proj = ";".join(f"{el}:s;p;d" for el in elements)
        else:
            default_proj = "random"
        wannier_num_wann = ask_int("num_wann", 40, minv=1)
        wannier_projections = ask("Wannier projections separated by semicolon", default_proj).strip() or default_proj
        wannier_dis_win = ask("dis_win_min dis_win_max (eV)", "-8 8").strip() or "-8 8"
        wannier_dis_froz = ask("dis_froz_min dis_froz_max (eV)", "-2 2").strip() or "-2 2"
        wannier90_exe = ask("wannier90.x executable", os.environ.get("WANNIER90_EXE", "wannier90.x")).strip() or "wannier90.x"
        postw90_exe = ask("postw90.x executable", os.environ.get("POSTW90_EXE", "postw90.x")).strip() or "postw90.x"

    # -----------------------------
    # Magnetism (RELAX always collinear; SOC electronic steps use noncollinear)
    # -----------------------------
    print(hr("-"))
    ispin_relax = choose("Relaxation magnetism (collinear)", [("ISPIN=1 (nonmag)", 1, ""), ("ISPIN=2 (collinear mag)", 2, "")], default_index=0)
    magmom_relax: Optional[str] = None
    if ispin_relax == 2:
        magmom_relax = ask("MAGMOM for relax (collinear, e.g. '5*0 3*2.0')", "").strip() or None

    # For non-SOC electronic pipeline, you may keep same ISPIN/MAGMOM
    ispin_elec = ispin_relax
    magmom_elec = magmom_relax

    # SOC electronic settings (ONLY if SOC pipeline requested and electronic steps selected)
    saxis = "0 0 1"
    isym_soc = -1
    icharg_soc_scf = 2
    magmom_soc: Optional[str] = None
    if gen_soc and need_electronic:
        print(hr("-"))
        print("SOC / noncollinear settings (used for SOC electronic steps only)")
        saxis = ask("SAXIS", "0 0 1").strip() or "0 0 1"
        isym_soc = ask_int("ISYM for SOC (recommended: -1 for maximum robustness)", -1, minv=-1, maxv=3)
        # SOC SCF starting strategy
        if do_scf:
            if gen_nosoc:
                if ask_yes_no("SOC SCF: initialize from no-SOC CHGCAR (set ICHARG=1)?", True):
                    icharg_soc_scf = 1
                    print("  -> SOC SCF will use ICHARG=1 (copy CHGCAR from no-SOC SCF into SOC-SCF folder).")
                else:
                    icharg_soc_scf = 2
            else:
                # If you do not generate a no-SOC SCF, we cannot seed from CHGCAR
                icharg_soc_scf = 2

        # LMAXMIX is set in the Core settings above (applies to both SOC and non-SOC steps).

        if ask_yes_no("Provide MAGMOM vector for SOC (3*NIONS) now?", False):
            print("SOC MAGMOM format: 3*NIONS numbers, e.g. '0 0 3  0 0 3  ...'")
            magmom_soc = ask("MAGMOM (SOC vector)", "").strip() or None
        else:
            magmom_soc = None

    # -----------------------------
    # Slab dipole correction (ONLY if slab present)
    # -----------------------------
    slab_ldipol = False
    slab_idipol = 3
    if mode in ("slab", "both"):
        slab_ldipol = ask_yes_no("Slab: enable dipole correction (LDIPOL)?", False)
        slab_idipol = ask_int("Slab: IDIPOL (direction; usually 3 = vacuum axis)", 3, minv=1, maxv=3)

    # -----------------------------
    # -----------------------------
    # KPOINTS setup (mesh + band path)
    # -----------------------------
    print(hr("-"))
    print("KPOINTS setup (RELAX/SCF/DOS/OPTICS meshes + BANDS k-path).")
    print("Tip: Choose 'VASPKIT' if you want to generate KPOINTS interactively (recommended).")
    print("     The wizard can launch VASPKIT after folders are created and then copy the generated KPOINTS")
    print("     to all pressure folders automatically.")

    kpoints_mode = choose(
        "Mesh KPOINTS for RELAX/SCF/DOS/OPTICS:",
        [
            ("Use VASPKIT interactively (recommended)", "vaspkit", "Launch VASPKIT later to generate/overwrite KPOINTS meshes"),
            ("Enter nk1 nk2 nk3 manually now", "manual", "Type meshes here; script writes KPOINTS automatically"),
            ("Keep script defaults for now", "defaults", "Write default meshes now; edit KPOINTS later"),
        ],
        default_index=0,
    )

    # Defaults (used if you don't override)
    bulk_k_relax = (11, 11, 11)
    bulk_k_scf = bulk_k_relax
    bulk_k_dos = (15, 15, 15)
    bulk_k_opt = bulk_k_dos

    slab_k_relax = (11, 11, 1)
    slab_k_scf = slab_k_relax
    slab_k_dos = (15, 15, 1)
    slab_k_opt = slab_k_dos

    # If using VASPKIT, reuse meshes by default (so you don't have to run VASPKIT many times)
    share_relax_scf = True
    share_dos_opt = True
    if kpoints_mode == "vaspkit":
        share_relax_scf = ask_yes_no("VASPKIT mode: use the SAME mesh for SCF as for RELAX?", True)
        share_dos_opt = ask_yes_no("VASPKIT mode: use the SAME (dense) mesh for OPTICS as for DOS?", True)

    if kpoints_mode == "manual":
        if mode in ("bulk", "both"):
            print(hr("-"))
            print("[Bulk] KPOINTS meshes")
            if do_relax:
                bulk_k_relax = _prompt_kmesh(bulk_k_relax)
            if do_scf:
                bulk_k_scf = _prompt_kmesh(bulk_k_relax)
            if do_dos:
                bulk_k_dos = _prompt_kmesh(bulk_k_dos)
            if do_optics:
                bulk_k_opt = _prompt_kmesh(bulk_k_opt)

        if mode in ("slab", "both"):
            print(hr("-"))
            print("[Slab] KPOINTS meshes")
            if do_relax:
                slab_k_relax = _prompt_kmesh(slab_k_relax)
            if do_scf:
                slab_k_scf = _prompt_kmesh(slab_k_relax)
            if do_dos:
                slab_k_dos = _prompt_kmesh(slab_k_dos)
            if do_optics:
                slab_k_opt = _prompt_kmesh(slab_k_opt)
    else:
        print("Mesh KPOINTS: using default mesh numbers for now (you can edit the written KPOINTS files later).")
        if ask_yes_no("Edit the default mesh numbers now? (optional)", False):
            if mode in ("bulk", "both"):
                print(hr("-"))
                print("[Bulk] Fallback meshes")
                if do_relax:
                    bulk_k_relax = _prompt_kmesh(bulk_k_relax)
                if do_scf:
                    bulk_k_scf = _prompt_kmesh(bulk_k_relax)
                if do_dos:
                    bulk_k_dos = _prompt_kmesh(bulk_k_dos)
                if do_optics:
                    bulk_k_opt = _prompt_kmesh(bulk_k_opt)

            if mode in ("slab", "both"):
                print(hr("-"))
                print("[Slab] Fallback meshes")
                if do_relax:
                    slab_k_relax = _prompt_kmesh(slab_k_relax)
                if do_scf:
                    slab_k_scf = _prompt_kmesh(slab_k_relax)
                if do_dos:
                    slab_k_dos = _prompt_kmesh(slab_k_dos)
                if do_optics:
                    slab_k_opt = _prompt_kmesh(slab_k_opt)

    # Band k-path KPOINTS (line-mode)
    band_kpath_mode = "placeholder"
    if do_band:
        band_kpath_mode = choose(
            "Band-structure KPOINTS (line-mode k-path):",
            [
                ("Generate with VASPKIT interactively (recommended)", "vaspkit", "Launch VASPKIT later to write line-mode KPOINTS"),
                ("Keep placeholder KPOINTS for now", "placeholder", "Write placeholder; replace later with VASPKIT"),
            ],
            default_index=0,
        )

    # Note: VASPKIT projected bands (212/213/214) require LORBIT=10 or 11 (this script defaults to 11).
    def _scheme_for(system_kind: str, ismear: int) -> str:
        # Tetrahedron methods require a Γ-centered mesh.
        tetra = {-4, -5, -14, -15}
        if int(ismear) in tetra:
            return "Gamma"
        # gamma-centered grids are common/safe; Monkhorst-Pack often used for cubic/orthogonal.
        return "Gamma" if system_kind == "slab" else "Monkhorst-Pack"

    # I/O for relax step only
    write_wav_relax = False
    write_chg_relax = False
    if do_relax:
        write_wav_relax = ask_yes_no("RELAX: write WAVECAR (LWAVE)?", False)
        write_chg_relax = ask_yes_no("RELAX: write CHGCAR (LCHARG)?", False)

    # Copy inputs
    copy_inputs = ask_yes_no("Copy POSCAR/POTCAR from current directory into step folders (if found)?", True)
    poscar_src = Path("POSCAR")
    potcar_src = Path("POTCAR")

    # -----------------------------
    # Generate folders
    # -----------------------------
    def _make_system_roots() -> List[Tuple[str, Path]]:
        roots: List[Tuple[str, Path]] = []
        if mode in ("bulk", "both"):
            roots.append(("bulk", out_root / f"{project}_bulk"))
        if mode in ("slab", "both"):
            roots.append(("slab", out_root / f"{project}_slab"))
        return roots

    roots = _make_system_roots()
    for _, r in roots:
        r.mkdir(parents=True, exist_ok=True)

    # Save a config snapshot for later extension
    config = {
        "project": project,
        "mode": mode,
        "pressures_gpa": pressures_gpa,
        "steps": {"relax": do_relax, "scf": do_scf, "dos": do_dos, "band": do_band, "optics": do_optics, "wannier": do_wannier},
        "pipelines": {
            "nosoc": gen_nosoc,
            "soc": gen_soc,
            "mbj_mode": mbj_mode,
            "selected": [dict(p) for p in pipeline_specs],
        },
        "common": {"encut": encut, "prec": prec, "lreal": lreal, "addgrid": addgrid, "lasph": lasph, "gga": gga, "ivdw": ivdw},
        "mbj": {"enabled": use_mbj_any, "cmbj": cmbj_value},
        "wannier": {
            "enabled": do_wannier,
            "num_wann": wannier_num_wann,
            "projections": wannier_projections,
            "dis_win": wannier_dis_win,
            "dis_froz": wannier_dis_froz,
        },
    }
    try:
        (out_root / "workflow_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    except Exception:
        pass

    for system_kind, sys_root in roots:
        sys_root.mkdir(parents=True, exist_ok=True)

        # Bulk uses pressure series; slab uses same pressure labels as "matched in-plane lattice" documentation
        for p_gpa in pressures_gpa:
            p_label = f"P{int(round(p_gpa))}" if abs(p_gpa - round(p_gpa)) < 1e-6 else f"P{p_gpa:g}"
            case_dir = sys_root / p_label
            case_dir.mkdir(parents=True, exist_ok=True)

            # Step names
            relax_name = "01_relax_ions" if system_kind == "slab" else "01_relax"

            # RELAX
            if do_relax:
                step_dir = case_dir / relax_name
                step_dir.mkdir(parents=True, exist_ok=True)

                pstress_kb = None
                if system_kind == "bulk" and do_relax and (isif_bulk in (3, 7)) and p_gpa is not None:
                    pstress_kb = float(p_gpa) * 10.0  # kB

                isif = isif_slab if system_kind == "slab" else isif_bulk
                nsw = nsw_slab if system_kind == "slab" else nsw_bulk

                relax_incar = _build_step_incar_relax(
                    system_kind=system_kind,
                    encut=encut,
                    ivdw=ivdw,
                    gga=gga,
                    isif=isif,
                    pstress_kb=pstress_kb,
                    ispin=ispin_relax,
                    magmom=magmom_relax,
                    ediff=ediff_relax,
                    ediffg=ediffg,
                    nsw=nsw,
                    ibrion=int(ibrion),
                    potim=potim,
                    ismear=ismear_relax,
                    sigma=sigma_relax,
                    lreal=lreal,
                    prec=prec,
                    addgrid=addgrid,
                    lasph=lasph,
                    write_wav=write_wav_relax,
                    write_chg=write_chg_relax,
                    slab_ldipol=slab_ldipol,
                    slab_idipol=slab_idipol,
                    lmaxmix=lmaxmix,
                    algo=algo,
                    ncore=ncore,
                    kpar=kpar,
                )
                write_incar_files(relax_incar, step_dir / "INCAR")
                mesh = slab_k_relax if system_kind == "slab" else bulk_k_relax
                write_kpoints_mesh(step_dir / "KPOINTS", mesh, title="RELAX mesh", scheme=_scheme_for(system_kind, ismear_relax))
                write_step_run_script(step_dir, soc=False)
                _write_text(step_dir / "README.txt", "\n".join([
                    "RELAX step (no SOC).",
                    "Outputs: CONTCAR (relaxed geometry), OUTCAR, vasp.out",
                    "Next: copy CONTCAR -> SCF*/POSCAR (use workflow runner).",
                    "",
                ]))

                if copy_inputs:
                    _copy_if_exists(poscar_src if poscar_src.exists() else None, step_dir / "POSCAR")
                    _copy_if_exists(potcar_src if potcar_src.exists() else None, step_dir / "POTCAR")

            # Electronic pipelines helper
            def _make_pipeline(spec: Dict[str, Any]) -> None:
                do_soc = bool(spec.get("soc"))
                use_mbj = bool(spec.get("mbj"))
                suffix = str(spec.get("suffix") or "")
                label = str(spec.get("label") or suffix or ("soc" if do_soc else "pbe"))

                def _step_name(prefix: str) -> str:
                    return prefix if not suffix else f"{prefix}_{suffix}"

                scf_name = _step_name("02_scf")
                dos_name = _step_name("03_dos")
                band_name = _step_name("04_band")
                opt_name = _step_name("05_optics")
                wannier_name = _step_name("05_wannier")

                # SCF
                if do_scf:
                    step_dir = case_dir / scf_name
                    step_dir.mkdir(parents=True, exist_ok=True)
                    scf_incar = _build_step_incar_scf(
                        system_kind=system_kind,
                        encut=encut,
                        ivdw=ivdw,
                        gga=gga,
                        do_soc=do_soc,
                        ediff=ediff_scf,
                        ismear=ismear_scf,
                        sigma=sigma_scf,
                        lreal=lreal,
                        prec=prec,
                        addgrid=addgrid,
                        lasph=lasph,
                        ispin=ispin_elec,
                        magmom_collinear=magmom_elec,
                        saxis=saxis,
                        magmom_soc=magmom_soc,
                        isym_soc=isym_soc,
                        lmaxmix=lmaxmix,
                        slab_ldipol=slab_ldipol,
                        slab_idipol=slab_idipol,
                        algo=algo,
                        ncore=ncore,
                        kpar=kpar,
                        icharg=(icharg_soc_scf if do_soc else 2),
                        use_mbj=use_mbj,
                        cmbj=cmbj_value,
                    )
                    write_incar_files(scf_incar, step_dir / "INCAR")
                    mesh = slab_k_scf if system_kind == "slab" else bulk_k_scf
                    write_kpoints_mesh(step_dir / "KPOINTS", mesh, title="SCF mesh", scheme=_scheme_for(system_kind, ismear_scf))
                    write_step_run_script(step_dir, soc=do_soc)
                    _write_text(step_dir / "README.txt", "\n".join([
                        f"SCF step (static) for pipeline: {label}.",
                        "MBJ: METAGGA=MBJ is enabled in this folder." if use_mbj else "PBE/GGA pipeline.",
                        "Writes: CHGCAR, WAVECAR (for DOS/BAND/OPTICS).",
                        "If you did relaxation: copy CONTCAR -> POSCAR here.",
                        "For production MBJ, seed this step from a converged PBE charge/WAVECAR when available." if use_mbj else "",
                        "",
                    ]))
                    if copy_inputs:
                        _copy_if_exists(poscar_src if poscar_src.exists() else None, step_dir / "POSCAR")
                        _copy_if_exists(potcar_src if potcar_src.exists() else None, step_dir / "POTCAR")

                # DOS
                if do_dos:
                    step_dir = case_dir / dos_name
                    step_dir.mkdir(parents=True, exist_ok=True)
                    dos_incar = _build_step_incar_dos(
                        system_kind=system_kind,
                        encut=encut,
                        ivdw=ivdw,
                        gga=gga,
                        do_soc=do_soc,
                        ediff=ediff_dos,
                        ismear=(ismear_dos_soc if do_soc else ismear_dos),
                        sigma=(sigma_dos_soc if do_soc else sigma_dos),
                        nedos=nedos,
                        emin=dos_emin,
                        emax=dos_emax,
                        lorbit=lorbit,
                        lreal=lreal,
                        prec=prec,
                        addgrid=addgrid,
                        lasph=lasph,
                        saxis=saxis,
                        magmom_soc=magmom_soc,
                        isym_soc=isym_soc,
                        lmaxmix=lmaxmix,
                        ispin=ispin_elec,
                        magmom_collinear=magmom_elec,
                        slab_ldipol=slab_ldipol,
                        slab_idipol=slab_idipol,
                        algo=algo,
                        ncore=ncore,
                        kpar=kpar,
                        use_mbj=use_mbj,
                        cmbj=cmbj_value,
                    )
                    write_incar_files(dos_incar, step_dir / "INCAR")
                    mesh = slab_k_dos if system_kind == "slab" else bulk_k_dos
                    write_kpoints_mesh(step_dir / "KPOINTS", mesh, title="DOS mesh (dense)", scheme=_scheme_for(system_kind, ismear_dos))
                    write_step_run_script(step_dir, soc=do_soc)
                    _write_text(step_dir / "README.txt", "\n".join([
                        f"DOS step (ICHARG=11) for pipeline: {label}.",
                        "Copy CHGCAR (and optionally WAVECAR) from SCF step before running.",
                        "Keep DOS and SCF in the same PBE/MBJ/SOC pipeline.",
                        "",
                    ]))
                    if copy_inputs:
                        _copy_if_exists(poscar_src if poscar_src.exists() else None, step_dir / "POSCAR")
                        _copy_if_exists(potcar_src if potcar_src.exists() else None, step_dir / "POTCAR")

                # BAND
                if do_band:
                    step_dir = case_dir / band_name
                    step_dir.mkdir(parents=True, exist_ok=True)
                    band_incar = _build_step_incar_band(
                        system_kind=system_kind,
                        encut=encut,
                        ivdw=ivdw,
                        gga=gga,
                        do_soc=do_soc,
                        ediff=ediff_band,
                        ismear=ismear_band,
                        sigma=sigma_band,
                        nedos=nedos_band,
                        nbands=(nbands_band_soc if do_soc else nbands_band_nosoc),
                        lorbit=lorbit,
                        lreal=lreal,
                        prec=prec,
                        addgrid=addgrid,
                        lasph=lasph,
                        saxis=saxis,
                        magmom_soc=magmom_soc,
                        isym_soc=isym_soc,
                        lmaxmix=lmaxmix,
                        ispin=ispin_elec,
                        magmom_collinear=magmom_elec,
                        slab_ldipol=slab_ldipol,
                        slab_idipol=slab_idipol,
                        algo=algo,
                        ncore=ncore,
                        kpar=kpar,
                        use_mbj=use_mbj,
                        cmbj=cmbj_value,
                    )
                    write_incar_files(band_incar, step_dir / "INCAR")
                    write_kpoints_band_placeholder(step_dir / "KPOINTS", system_kind=system_kind)
                    write_step_run_script(step_dir, soc=do_soc)
                    _write_text(step_dir / "README.txt", "\n".join([
                        f"BAND step (ICHARG=11) for pipeline: {label}.",
                        "Copy CHGCAR (and optionally WAVECAR) from SCF step before running.",
                        "Replace KPOINTS with a line-mode k-path (use VASPKIT).",
                        "Keep BAND and SCF in the same PBE/MBJ/SOC pipeline.",
                        "",
                    ]))
                    if copy_inputs:
                        _copy_if_exists(poscar_src if poscar_src.exists() else None, step_dir / "POSCAR")
                        _copy_if_exists(potcar_src if potcar_src.exists() else None, step_dir / "POTCAR")

                # OPTICS
                if do_optics:
                    step_dir = case_dir / opt_name
                    step_dir.mkdir(parents=True, exist_ok=True)
                    opt_incar = _build_step_incar_optics(
                        system_kind=system_kind,
                        encut=encut,
                        ivdw=ivdw,
                        gga=gga,
                        do_soc=do_soc,
                        ediff=ediff_opt,
                        ismear=ismear_opt,
                        sigma=sigma_opt,
                        nbands=(nbands_opt_soc if do_soc else nbands_opt_nosoc),
                        cshift=cshift_opt,
                        nedos=nedos_opt,
                        lreal=lreal,
                        prec=prec,
                        addgrid=addgrid,
                        lasph=lasph,
                        saxis=saxis,
                        magmom_soc=magmom_soc,
                        isym_soc=isym_soc,
                        lmaxmix=lmaxmix,
                        ispin=ispin_elec,
                        magmom_collinear=magmom_elec,
                        slab_ldipol=slab_ldipol,
                        slab_idipol=slab_idipol,
                        algo=algo,
                        ncore=ncore,
                        kpar=kpar,
                        use_mbj=use_mbj,
                        cmbj=cmbj_value,
                    )
                    write_incar_files(opt_incar, step_dir / "INCAR")
                    mesh = slab_k_opt if system_kind == "slab" else bulk_k_opt
                    write_kpoints_mesh(step_dir / "KPOINTS", mesh, title="OPTICS mesh (dense)", scheme=_scheme_for(system_kind, ismear_opt))
                    write_step_run_script(step_dir, soc=do_soc)
                    _write_text(step_dir / "README.txt", "\n".join([
                        "OPTICS step (LOPTICS; ICHARG=11).",
                        "Copy CHGCAR (and optionally WAVECAR) from SCF step before running.",
                        "Ensure NBANDS is large enough (many empty states are needed).",
                        "",
                    ]))
                    if copy_inputs:
                        _copy_if_exists(poscar_src if poscar_src.exists() else None, step_dir / "POSCAR")
                        _copy_if_exists(potcar_src if potcar_src.exists() else None, step_dir / "POTCAR")

                # WANNIER
                if do_wannier:
                    step_dir = case_dir / wannier_name
                    step_dir.mkdir(parents=True, exist_ok=True)
                    wannier_incar = _build_step_incar_band(
                        system_kind=system_kind,
                        encut=encut,
                        ivdw=ivdw,
                        gga=gga,
                        do_soc=do_soc,
                        ediff=ediff_band,
                        ismear=ismear_band,
                        sigma=sigma_band,
                        nedos=nedos_band,
                        nbands=(nbands_band_soc if do_soc else nbands_band_nosoc),
                        lorbit=lorbit,
                        lreal=lreal,
                        prec=prec,
                        addgrid=addgrid,
                        lasph=lasph,
                        saxis=saxis,
                        magmom_soc=magmom_soc,
                        isym_soc=isym_soc,
                        lmaxmix=lmaxmix,
                        ispin=ispin_elec,
                        magmom_collinear=magmom_elec,
                        slab_ldipol=slab_ldipol,
                        slab_idipol=slab_idipol,
                        algo=algo,
                        ncore=ncore,
                        kpar=kpar,
                        use_mbj=use_mbj,
                        cmbj=cmbj_value,
                    )
                    wannier_incar.set("SYSTEM", f"{system_kind} WANNIER {label}", "Workflow step")
                    wannier_incar.set("LWANNIER90", ".TRUE.", "Enable VASP Wannier90 interface")
                    wannier_incar.set("LWANNIER90_RUN", ".FALSE.", "Write files for external wannier90 run")
                    wannier_incar.set("LWRITE_MMN_AMN", ".TRUE.", "Write AMN/MMN files for wannier90")
                    wannier_incar.set("LWRITE_UNK", ".FALSE.", "Do not write UNK files by default")
                    wannier_incar.set("NUM_WANN", int(wannier_num_wann), "Number of Wannier functions")
                    wannier_incar.set("LCHARG", ".FALSE.", "Wannier interface does not need to write CHGCAR")
                    wannier_incar.set("LWAVE", ".FALSE.", "Do not rewrite WAVECAR in Wannier interface step")
                    write_incar_files(wannier_incar, step_dir / "INCAR")
                    mesh = slab_k_dos if system_kind == "slab" else bulk_k_dos
                    write_kpoints_mesh(step_dir / "KPOINTS", mesh, title="WANNIER uniform mesh", scheme=_scheme_for(system_kind, ismear_band))
                    write_wannier90_win(
                        step_dir / "wannier90.win",
                        num_wann=wannier_num_wann,
                        projections=wannier_projections,
                        dis_win=wannier_dis_win,
                        dis_froz=wannier_dis_froz,
                    )
                    write_step_run_script(step_dir, soc=do_soc)
                    write_wannier90_runner(step_dir, wannier90_exe=wannier90_exe, postw90_exe=postw90_exe)
                    _write_text(step_dir / "README.txt", "\n".join([
                        f"WANNIER step for pipeline: {label}.",
                        "Run order: copy CHGCAR/WAVECAR from the matching SCF folder, run VASP here, then run ./run_wannier90.sh.",
                        "Use a uniform KPOINTS mesh for AMN/MMN generation, not the line-mode BAND KPOINTS.",
                        "Edit wannier90.win projections/num_wann/windows before production if needed.",
                        "",
                    ]))
                    if copy_inputs:
                        _copy_if_exists(poscar_src if poscar_src.exists() else None, step_dir / "POSCAR")
                        _copy_if_exists(potcar_src if potcar_src.exists() else None, step_dir / "POTCAR")

            if need_electronic:
                for spec in pipeline_specs:
                    _make_pipeline(spec)

            # Case-level README
            case_lines = [
                f"CASE: {case_dir.name}",
                f"System: {system_kind}",
                f"Pressure label: {p_label} (GPa={p_gpa:g})",
                "",
                "This workflow was generated by the VASP INCAR workflow wizard.",
                "Use the workflow runner to copy outputs between steps and run steps safely.",
                "",
                "Typical order:",
                "  RELAX (no SOC) -> SCF (PBE/MBJ/SOC pipeline) -> DOS/BAND/OPTICS/WANNIER (matching pipeline)",
                "",
                "Notes:",
                "  - DOS/BAND/OPTICS/WANNIER require CHGCAR/WAVECAR from the matching SCF pipeline.",
                "  - MBJ folders use METAGGA=MBJ; seed from a converged PBE charge/WAVECAR when possible.",
                "  - BAND requires a line-mode KPOINTS path (use VASPKIT).",
                "  - WANNIER requires a uniform KPOINTS mesh and a checked wannier90.win.",
            ]
            if system_kind == "bulk" and pressures_gpa != [0.0]:
                case_lines.append("  - Bulk pressure is applied via PSTRESS in RELAX (VC-relax ISIF=3/7).")
            if system_kind == "slab" and pressures_gpa != [0.0]:
                case_lines.append("  - Slab 'pressure' is pressure-matched via bulk in-plane lattice (do NOT use PSTRESS for slabs).")
            _write_text(case_dir / "README_case.txt", "\n".join(case_lines))

        # System root README
        root_lines = [
            f"{project} – {system_kind} workflow",
            "",
            "Folders:",
            "  P0/, P2/, ...  pressure-labeled cases",
            "",
            "Inside each case:",
            "  01_relax*/   (optional) geometry optimization (no SOC)",
            "  02_scf*/     SCF static (writes CHGCAR/WAVECAR)",
            "  03_dos*/     DOS (ICHARG=11)",
            "  04_band*/    band structure (ICHARG=11, line-mode KPOINTS required)",
            "  05_optics*/  optical properties (LOPTICS; many empty bands)",
            "  05_wannier*/ VASP Wannier90 interface + wannier90.win",
            "",
            "Use the workflow runner to manage copying CONTCAR/CHGCAR/WAVECAR and to launch VASPKIT/py4vasp.",
        ]
        _write_text(sys_root / "README_system.txt", "\n".join(root_lines))

    print(hr("="))
    print(f"Workflow generated under: {out_root}")
    print("Next:")
    print("  - Copy your POSCAR/POTCAR into the step folders (if not already copied)")
    print("  - Use the workflow runner to run RELAX -> SCF -> DOS/BAND/OPTICS/WANNIER and to use VASPKIT/py4vasp")

    # -----------------------------
    # Optional: generate KPOINTS via VASPKIT (interactive)
    # -----------------------------
    def _kind_of_step_dir(p: Path) -> str:
        """Return 'bulk' or 'slab' based on parent folder names, else 'unknown'."""
        for parent in p.parents:
            name = parent.name.lower()
            if name.endswith("_bulk"):
                return "bulk"
            if name.endswith("_slab"):
                return "slab"
        return "unknown"

    def _run_vaspkit_in_dir(wd: Path) -> bool:
        exe = os.environ.get("VASPKIT", "vaspkit")
        try:
            print(hr("-"))
            print(f"Launching VASPKIT in: {wd}")
            subprocess.run([exe], cwd=str(wd), check=False)
            return True
        except FileNotFoundError:
            print(f"ERROR: '{exe}' not found. Set $VASPKIT or ensure 'vaspkit' is in PATH.")
            return False
        except Exception as e:
            print(f"ERROR running VASPKIT: {e}")
            return False

    def _copy_kpoints_from(src_dir: Path, targets: List[Path]) -> None:
        kp = src_dir / "KPOINTS"
        if not kp.exists():
            print("  WARNING: KPOINTS not found after VASPKIT run; skipping copy.")
            return
        for t in targets:
            if t.resolve() == src_dir.resolve():
                continue
            try:
                shutil.copy2(kp, t / "KPOINTS")
            except Exception:
                pass

    # Mesh KPOINTS (RELAX/SCF/DOS/OPTICS/WANNIER)
    if kpoints_mode == "vaspkit":
        if ask_yes_no("Launch VASPKIT now to generate mesh KPOINTS for the workflow folders?", True):
            # Collect step directories
            relax_dirs = sorted([d for d in out_root.rglob("01_relax") if d.is_dir()])
            scf_dirs   = sorted([d for d in out_root.rglob("02_scf*") if d.is_dir()])
            dos_dirs   = sorted([d for d in out_root.rglob("03_dos*") if d.is_dir()])
            opt_dirs   = sorted([d for d in out_root.rglob("05_optics*") if d.is_dir()])
            wannier_dirs = sorted([d for d in out_root.rglob("05_wannier*") if d.is_dir()])

            for kind in ("bulk", "slab"):
                r = [d for d in relax_dirs if _kind_of_step_dir(d) == kind]
                s = [d for d in scf_dirs   if _kind_of_step_dir(d) == kind]
                d = [d for d in dos_dirs   if _kind_of_step_dir(d) == kind]
                o = [d for d in opt_dirs   if _kind_of_step_dir(d) == kind]
                w = [d for d in wannier_dirs if _kind_of_step_dir(d) == kind]

                # RELAX/SCF mesh
                if r or s:
                    if share_relax_scf:
                        targets = r + s
                        rep = r[0] if r else s[0]
                        if not (rep / "POSCAR").exists():
                            print(hr("-"))
                            print(f"Skipping {kind} RELAX/SCF VASPKIT mesh: POSCAR not found in {rep}")
                        else:
                            print(hr("-"))
                            print(f"[{kind.upper()}] Generate a mesh KPOINTS for RELAX/SCF")
                            print("In VASPKIT: choose KPOINTS generation (often task 102) and write KPOINTS, then exit.")
                            if _run_vaspkit_in_dir(rep):
                                _copy_kpoints_from(rep, targets)
                                print(f"Copied KPOINTS to {len(targets)} folders.")
                    else:
                        # Separate RELAX and SCF meshes
                        if r:
                            rep = r[0]
                            if (rep / "POSCAR").exists():
                                print(hr("-"))
                                print(f"[{kind.upper()}] Generate a mesh KPOINTS for RELAX")
                                print("In VASPKIT: choose KPOINTS generation (often task 102) and write KPOINTS, then exit.")
                                if _run_vaspkit_in_dir(rep):
                                    _copy_kpoints_from(rep, r)
                                    print(f"Copied KPOINTS to {len(r)} folders.")
                        if s:
                            rep = s[0]
                            if (rep / "POSCAR").exists():
                                print(hr("-"))
                                print(f"[{kind.upper()}] Generate a mesh KPOINTS for SCF")
                                print("In VASPKIT: choose KPOINTS generation (often task 102) and write KPOINTS, then exit.")
                                if _run_vaspkit_in_dir(rep):
                                    _copy_kpoints_from(rep, s)
                                    print(f"Copied KPOINTS to {len(s)} folders.")

                # DOS/OPTICS/WANNIER dense mesh
                if d or o or w:
                    if share_dos_opt:
                        targets = d + o + w
                        rep = d[0] if d else (w[0] if w else o[0])
                        if not (rep / "POSCAR").exists():
                            print(hr("-"))
                            print(f"Skipping {kind} DOS/OPTICS/WANNIER VASPKIT mesh: POSCAR not found in {rep}")
                        else:
                            print(hr("-"))
                            print(f"[{kind.upper()}] Generate a DENSE mesh KPOINTS for DOS/OPTICS/WANNIER")
                            print("In VASPKIT: choose KPOINTS generation (often task 102) and write KPOINTS, then exit.")
                            if _run_vaspkit_in_dir(rep):
                                _copy_kpoints_from(rep, targets)
                                print(f"Copied KPOINTS to {len(targets)} folders.")
                    else:
                        if d:
                            rep = d[0]
                            if (rep / "POSCAR").exists():
                                print(hr("-"))
                                print(f"[{kind.upper()}] Generate a DENSE mesh KPOINTS for DOS")
                                print("In VASPKIT: choose KPOINTS generation (often task 102) and write KPOINTS, then exit.")
                                if _run_vaspkit_in_dir(rep):
                                    _copy_kpoints_from(rep, d)
                                    print(f"Copied KPOINTS to {len(d)} folders.")
                        if o:
                            rep = o[0]
                            if (rep / "POSCAR").exists():
                                print(hr("-"))
                                print(f"[{kind.upper()}] Generate a DENSE mesh KPOINTS for OPTICS")
                                print("In VASPKIT: choose KPOINTS generation (often task 102) and write KPOINTS, then exit.")
                                if _run_vaspkit_in_dir(rep):
                                    _copy_kpoints_from(rep, o)
                                    print(f"Copied KPOINTS to {len(o)} folders.")
                        if w:
                            rep = w[0]
                            if (rep / "POSCAR").exists():
                                print(hr("-"))
                                print(f"[{kind.upper()}] Generate a DENSE mesh KPOINTS for WANNIER")
                                print("In VASPKIT: choose KPOINTS generation (often task 102) and write KPOINTS, then exit.")
                                if _run_vaspkit_in_dir(rep):
                                    _copy_kpoints_from(rep, w)
                                    print(f"Copied KPOINTS to {len(w)} folders.")

    # Band k-path KPOINTS (line-mode)
    if do_band and band_kpath_mode == "vaspkit":
        if ask_yes_no("Launch VASPKIT now to generate line-mode KPOINTS for the BANDS folders?", True):
            band_dirs = sorted([d for d in out_root.rglob("04_band*") if d.is_dir()])
            for kind in ("bulk", "slab"):
                b = [d for d in band_dirs if _kind_of_step_dir(d) == kind]
                if not b:
                    continue
                rep = b[0]
                if not (rep / "POSCAR").exists():
                    print(hr("-"))
                    print(f"Skipping {kind} band KPATH: POSCAR not found in {rep}")
                    continue
                print(hr("-"))
                print(f"[{kind.upper()}] Generate BAND-STRUCTURE line-mode KPOINTS (k-path)")
                print("In VASPKIT: choose Band-Structure KPOINTS / KPATH generation (menu item varies by version),")
                print("then write KPOINTS, then exit.")
                if _run_vaspkit_in_dir(rep):
                    # If VASPKIT produced PRIMCELL.vasp/KPATH.in, attempt to promote them in this representative band folder.
                    # (We do NOT propagate PRIMCELL across pressures automatically, because the relaxed lattice may differ.)
                    try:
                        _promote_vaspkit_band_outputs(rep.parent, rep)
                    except Exception:
                        pass
                    _copy_kpoints_from(rep, b)
                    print(f"Copied KPOINTS to {len(b)} folders.")
    print(hr("="))

    return out_root


# -----------------------------
# INCAR file reader + interactive editor (online/offline suggestions)
# -----------------------------

def parse_incar_file(path: Path) -> IncarState:
    """
    Parse a VASP INCAR file into an IncarState.

    Robust parsing rules (to avoid accidentally treating section headings as tags):
      - Only parse real assignments that contain '='.
      - For the left-hand side (before '='), take the *last token* as the tag name.
        This allows lines like: "Global Parameters ISTART = 1" → ISTART=1
      - Ignore blank lines and comment lines starting with '#', '!' or ';'.
      - Inline comments beginning with '!' or '#' are captured (best-effort) into state.comments.
    """
    st = IncarState()
    p = Path(path).expanduser()

    if not p.exists():
        raise FileNotFoundError(str(p))

    tag_token_re = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

    for lineno, raw in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("#", "!", ";")):
            continue

        # Split off inline comment (best effort)
        comment = ""
        cut = None
        for c in ("!", "#"):
            j = line.find(c)
            if j != -1:
                cut = j if cut is None else min(cut, j)
        if cut is not None:
            comment = line[cut + 1 :].strip()
            line = line[:cut].strip()

        if not line:
            continue

        # IMPORTANT: Do not attempt to parse "TAG VALUE" lines.
        # That format is ambiguous and can accidentally consume headings like
        # "Global Parameters ..." or "DFT-D3 Correction ...".
        if "=" not in line:
            continue

        left, right = line.split("=", 1)
        lhs = left.strip()
        if not lhs:
            continue

        tag_candidate = lhs.split()[-1].strip()
        if not tag_token_re.match(tag_candidate):
            continue

        tag_u = tag_candidate.upper()
        val = right.strip()

        st.tags[tag_u] = val
        if comment:
            st.comments[tag_u] = comment

    return st


def write_incar_preserving_format(original_incar: Path, state: IncarState, out_path: Path) -> None:
    """
    Write an INCAR by patching values into an existing INCAR file/template, while
    preserving the original formatting as much as possible (headers, blank lines,
    alignment, inline comments, section headings, etc.).

    Rules:
      - Existing assignment lines are updated in-place (only the RHS value part is replaced).
      - Inline comments starting with '!' or '#' are preserved.
      - If the RHS contains a parenthetical suffix like '(...)', it is preserved.
      - Tags present in `state` but not found in the original file are appended at the end.
    """
    orig = Path(original_incar).expanduser()
    outp = Path(out_path).expanduser()

    lines = orig.read_text(encoding="utf-8", errors="ignore").splitlines(True)
    tag_token_re = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

    present: set[str] = set()
    out_lines: List[str] = []

    for raw in lines:
        # Preserve line endings exactly
        end = ""
        body = raw
        if raw.endswith("\r\n"):
            end = "\r\n"
            body = raw[:-2]
        elif raw.endswith("\n"):
            end = "\n"
            body = raw[:-1]

        stripped = body.strip()
        if (not stripped) or stripped.startswith(("#", "!", ";")) or ("=" not in body):
            out_lines.append(raw)
            continue

        eq = body.find("=")
        lhs_raw = body[:eq]
        rhs_raw = body[eq + 1 :]

        lhs_stripped = lhs_raw.strip()
        if not lhs_stripped:
            out_lines.append(raw)
            continue

        tag_candidate = lhs_stripped.split()[-1].strip()
        if not tag_token_re.match(tag_candidate):
            out_lines.append(raw)
            continue

        tag_u = tag_candidate.upper()
        if tag_u not in state.tags:
            out_lines.append(raw)
            continue

        present.add(tag_u)
        new_value = str(state.tags[tag_u]).strip()

        # Preserve inline comment starting with ! or # on the RHS
        idx_comment = None
        for c in ("!", "#"):
            j = rhs_raw.find(c)
            if j != -1:
                idx_comment = j if idx_comment is None else min(idx_comment, j)

        if idx_comment is not None:
            rhs_val = rhs_raw[:idx_comment]
            rhs_comment = rhs_raw[idx_comment:]
        else:
            rhs_val = rhs_raw
            rhs_comment = ""

        # Preserve leading whitespace after '='
        lead_ws_len = len(rhs_val) - len(rhs_val.lstrip(" 	"))
        lead_ws = rhs_val[:lead_ws_len]
        val_body = rhs_val[lead_ws_len:]

        # Preserve trailing whitespace before inline comment
        val_body_rstrip = val_body.rstrip(" 	")
        trail_ws = val_body[len(val_body_rstrip):]

        # Preserve parenthetical suffix like '(...)' if present
        vp = val_body_rstrip
        paren_start = vp.find("(")
        if paren_start != -1:
            prefix = vp[:paren_start]
            suffix = vp[paren_start:]
            gap = prefix[len(prefix.rstrip(" 	")):]
            new_vp = new_value + gap + suffix
        else:
            new_vp = new_value

        new_rhs = lead_ws + new_vp + trail_ws + rhs_comment
        out_lines.append(lhs_raw + "=" + new_rhs + end)

    # Append tags that were not present in the original file
    missing = [t for t in state.tags.keys() if t not in present]
    if missing:
        if out_lines and not out_lines[-1].endswith("\n"):
            out_lines[-1] = out_lines[-1] + "\n"
        out_lines.append("\n")
        for t in missing:
            out_lines.append(f"{t} = {state.tags[t]}\n")

    outp.write_text("".join(out_lines), encoding="utf-8")


def _gather_text_files(paths: List[Path], max_files: int = 500) -> List[Path]:
    """
    Collect reasonable text files from a list of file/dir paths for local hint indexing.
    """
    out: List[Path] = []
    exts = {".txt", ".md", ".rst", ".log", ".in", ".incar"}

    for p in paths:
        p = Path(p).expanduser()
        if not p.exists():
            continue
        if p.is_file():
            out.append(p)
            continue
        if p.is_dir():
            for root, dirs, files in os.walk(p):
                # skip hidden dirs
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                for fn in files:
                    if fn.startswith("."):
                        continue
                    fp = Path(root) / fn
                    if fp.suffix.lower() in exts:
                        try:
                            if fp.stat().st_size > 2_000_000:  # 2 MB
                                continue
                        except OSError:
                            continue
                        out.append(fp)
                        if len(out) >= max_files:
                            return out
    return out


def index_local_hints(paths: List[Path]) -> Dict[str, Dict[str, List[str]]]:
    """
    Build a local hint index from text files that contain INCAR-like lines.

    Returns:
        hints[tag][value] -> list of "source:line note"
    """
    files = _gather_text_files(paths)
    hints: Dict[str, Dict[str, List[str]]] = {}

    for fp in files:
        try:
            lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue

        for i, line in enumerate(lines, start=1):
            s = line.strip()
            if not s or s.startswith(("#", "!", ";")):
                continue
            m = _HINT_LINE_RE.match(s)
            if not m:
                continue
            tag = m.group(1).upper().strip()
            val = (m.group(2) or "").strip()
            note = (m.group(3) or "").strip()

            # Remove trailing inline comment marker if present in value region
            for c in ("#", "!"):
                if c in val:
                    val = val.split(c, 1)[0].strip()

            if not tag or not val:
                continue

            # Keep entries short
            val = re.sub(r"\s+", " ", val).strip()
            note = re.sub(r"\s+", " ", note).strip()

            src = f"{fp.name}:{i}"
            if note:
                src = f"{src} — {note}"

            hints.setdefault(tag, {}).setdefault(val, []).append(src)

    return hints


def _find_title_for_incar_tag(tag: str, cache: Cache) -> Optional[str]:
    t_u = tag.strip().upper()
    for title in cache.tags:
        if incar_tag_from_page_title(title).upper() == t_u:
            return title
    return None


def get_tag_info_for_tag(
    tag: str,
    cache: Cache,
    online: bool,
    options_db: Optional[Dict[str, Any]] = None,
) -> WikiTagInfo:
    """
    Retrieve WikiTagInfo for an INCAR tag, with offline fallbacks:
      - wiki cache (if available)
      - options_db (Value→Meaning)
    """
    tag_u = tag.strip().upper()
    title = _find_title_for_incar_tag(tag_u, cache)
    if title:
        info = get_tag_info(cache, title, online=online)
    else:
        # Unknown to category list; still allow editing
        info = WikiTagInfo(page_title=tag_u, incar_tag=tag_u)

    # Inject options from options_db if wiki didn't yield any
    if options_db and not info.option_map:
        tdb = options_db.get("tags") if isinstance(options_db.get("tags"), dict) else options_db
        if isinstance(tdb, dict):
            ent = tdb.get(tag_u)
            if isinstance(ent, dict) and ent.get("options"):
                info.option_map = ent.get("options")
                info.option_map_sources = ent.get("sources")
                info.option_map_confidence = ent.get("confidence")

    return info


def prompt_value_for_existing_tag(
    tag: str,
    current_value: str,
    info: WikiTagInfo,
    local_hints: Optional[Dict[str, Dict[str, List[str]]]] = None,
) -> Tuple[str, Optional[str]]:
    """
    Prompt for a new value for an existing tag, offering:
      - wiki/options_db value→meaning mapping (if available)
      - built-in enum menus
      - local hints (from user docs)
      - manual entry
    Returns (action, value):
      action: "set", "keep", "delete"
      value: new value when action=="set"
    """
    tag_u = tag.strip().upper()
    local_vals = {}
    if local_hints and tag_u in local_hints:
        local_vals = local_hints.get(tag_u, {})

    print("")
    print(hr("-"))
    print(f"TAG: {tag_u}")
    print(f"Current: {current_value}")
    if info.vtype:
        print(f"Type:    {info.vtype}")
    if info.default:
        print(f"Default: {info.default}")
    if info.description:
        d = re.sub(r"\s+", " ", info.description).strip()
        if len(d) > 220:
            d = d[:217] + "..."
        print(f"Desc:    {d}")
    if info.url:
        print(f"URL:     {info.url}")

    if info.option_map:
        try:
            nopt = len(info.option_map)
        except Exception:
            nopt = 0
        if nopt:
            conf = info.option_map_confidence
            cstr = f"{conf:.2f}" if isinstance(conf, (int, float)) else "?"
            print(f"Wiki/options: {nopt} values (confidence ~ {cstr})")

    if local_vals:
        print(f"Local hints: {len(local_vals)} distinct values found in local docs")

    actions: List[Tuple[str, str, str]] = []
    if info.option_map:
        actions.append(("Pick from wiki/options list", "WIKI", "Value→meaning list from wiki/options DB"))
    if tag_u in ENUM_OPTIONS:
        actions.append(("Pick from built-in menu", "ENUM", "Curated menu for common tags"))
    if local_vals:
        actions.append(("Pick from local hints", "LOCAL", "Values found in your local docs/snippets"))
    actions.append(("Manual entry", "MANUAL", "Type a value string manually"))
    actions.append(("Keep unchanged", "KEEP", "Do not change this tag"))
    actions.append(("Delete this tag", "DELETE", "Remove from INCAR"))

    choice = choose("Action", actions, default_index=0)

    if choice == "KEEP":
        return "keep", None
    if choice == "DELETE":
        return "delete", None

    if choice == "WIKI":
        val = choose_from_option_map(tag_u, info.option_map or {})
        return ("set", val.strip())

    if choice == "ENUM":
        # reuse enum chooser logic but default to current value if possible
        opts = [(label, value, helptext) for (label, value, helptext) in ENUM_OPTIONS[tag_u]]
        default_idx = 0
        # try current value match
        for i, (_, v, _) in enumerate(opts):
            if str(v).strip().upper() == str(current_value).strip().upper():
                default_idx = i
                break
        picked = choose(f"Choose value for {tag_u}", opts, default_index=default_idx)

        # Handle sentinel choices
        if str(picked) == "__MP_ORDER__":
            order = ask_int("Methfessel-Paxton order (>0)", 3, minv=1)
            return "set", str(order)
        if str(picked) == "__CUSTOM_FLOAT__":
            default_float = 0.05
            try:
                default_float = float(str(current_value).replace("D", "E").replace("d", "e"))
            except Exception:
                default_float = 0.05
            v = ask_float(f"Value for {tag_u} (e.g., eV)", default_float)
            return "set", f"{v:g}"
        if str(picked) == "__CUSTOM_INT__":
            default_int = 0
            try:
                default_int = int(str(current_value))
            except Exception:
                default_int = 0
            v = ask_int(f"Value for {tag_u}", default_int)
            return "set", str(v)
        if str(picked) == "__CUSTOM_STR__":
            v = ask(f"Value for {tag_u}", current_value)
            return "set", v.strip()

        return "set", str(picked).strip()

    if choice == "LOCAL":
        # Flatten local hints into a choice list
        items: List[Tuple[str, str, str]] = []
        # sort by value length then value
        for v in sorted(local_vals.keys(), key=lambda x: (len(x), x.lower())):
            srcs = local_vals.get(v, [])
            hint = "; ".join(srcs[:2])
            if len(srcs) > 2:
                hint += f"; +{len(srcs)-2} more"
            if len(hint) > 90:
                hint = hint[:87] + "..."
            items.append((v, v, hint))
        items.append(("Manual entry", "__MANUAL__", "Type value manually"))
        picked = choose(f"Choose local value for {tag_u}", items, default_index=0)
        if picked == "__MANUAL__":
            v = ask(f"Value for {tag_u}", current_value)
            return "set", v.strip()
        return "set", str(picked).strip()

    # MANUAL
    v = ask(f"Enter value for {tag_u}", current_value)
    return "set", v.strip()


def incar_editor_flow(
    state: IncarState,
    cache: Cache,
    online: bool,
    options_db: Dict[str, Any],
) -> None:
    """
    Read an existing INCAR and edit tags interactively with online/offline suggestions.
    """
    print(hr("="))
    print("INCAR interactive editor (load → suggest options → edit → save)")
    print(hr("="))

    incar_path = Path(ask("Path to INCAR file", "INCAR")).expanduser()
    if not incar_path.exists():
        print(f"File not found: {incar_path}")
        return

    try:
        loaded = parse_incar_file(incar_path)
    except Exception as e:
        print(f"Failed to parse INCAR: {e}")
        return

    print(f"Loaded {len(loaded.tags)} tags from {incar_path}")

    if state.tags:
        mode = choose(
            "Import mode",
            [
                ("Replace current state", "REPLACE", "Discard current tags and use the loaded INCAR"),
                ("Merge into current state", "MERGE", "Merge loaded tags into current (loaded overwrites)"),
            ],
            default_index=1,
        )
    else:
        mode = "REPLACE"

    if mode == "REPLACE":
        state.tags = dict(loaded.tags)
        state.comments = dict(loaded.comments)
    else:
        for t, v in loaded.tags.items():
            state.set(t, v, loaded.comments.get(t, ""))

    # Local hints (optional)
    local_hints: Dict[str, Dict[str, List[str]]] = {}
    # Auto-detect common hint files in CWD / script dir
    auto_files: List[Path] = []
    for cand in [
        "vaspKIT CODE FOR DIFFERENT CALCULATION.txt",
        "VaspKIT CODE FOR DIFFERENT CALCULATION.txt",
        "vaspkit code for different calculation.txt",
        "vaspkit_incar_templates.txt",
        "INCAR.templates.txt",
    ]:
        fp = Path.cwd() / cand
        if fp.exists() and fp.is_file():
            auto_files.append(fp)
        fp2 = Path(__file__).resolve().parent / cand
        if fp2.exists() and fp2.is_file() and fp2 not in auto_files:
            auto_files.append(fp2)

    if auto_files and ask_yes_no(f"Load local hint file(s) ({len(auto_files)} found)?", True):
        local_hints = index_local_hints(auto_files)
        print(f"Indexed local hints: {sum(len(v) for v in local_hints.values())} tags with hints.")

    # Allow user to add extra hint paths
    if ask_yes_no("Add more local docs/snippet paths for hinting?", False):
        while True:
            p = ask("Enter a file or directory path (blank to stop)", "").strip()
            if not p:
                break
            new_hints = index_local_hints([Path(p)])
            # merge
            for tag, vals in new_hints.items():
                for val, srcs in vals.items():
                    local_hints.setdefault(tag, {}).setdefault(val, []).extend(srcs)
            print("Added hints.")

    def review_all() -> None:
        tags = sorted(state.tags.keys())
        if not tags:
            print("No tags in current state.")
            return

        for idx, tag in enumerate(tags, start=1):
            cur = state.tags.get(tag, "")
            print("")
            print(hr("="))
            print(f"[{idx}/{len(tags)}] {tag} = {cur}")
            print(hr("="))

            info = get_tag_info_for_tag(tag, cache, online, options_db)

            act = choose(
                "Next action",
                [
                    ("Keep", "KEEP", "Leave this tag unchanged"),
                    ("Edit", "EDIT", "Change the value with suggestions"),
                    ("Delete", "DEL", "Remove this tag"),
                    ("Show wiki excerpt", "EXCERPT", "Print more wiki excerpt (if cached)"),
                    ("Quit review", "QUIT", "Stop reviewing"),
                ],
                default_index=0,
            )

            if act == "KEEP":
                continue
            if act == "DEL":
                state.delete(tag)
                continue
            if act == "EXCERPT":
                if info.text_excerpt:
                    print(hr("-"))
                    print(info.text_excerpt[:1500] + ("..." if len(info.text_excerpt) > 1500 else ""))
                else:
                    print("No excerpt cached for this tag (try online Tag Explorer first).")
                # then continue to edit prompt
                if not ask_yes_no("Edit this tag now?", False):
                    continue
                act = "EDIT"
            if act == "QUIT":
                break

            if act == "EDIT":
                action, val = prompt_value_for_existing_tag(tag, cur, info, local_hints)
                if action == "delete":
                    state.delete(tag)
                elif action == "set" and val is not None:
                    state.set(tag, val, state.comments.get(tag, ""))
                else:
                    # keep
                    pass

    while True:
        print("")
        print(hr("-"))
        print("INCAR editor menu")
        print(hr("-"))
        print(f"Current tags: {len(state.tags)}")
        print(f"INCAR file:   {incar_path}")
        print("")
        print("1) Review/edit all tags (step-through)")
        print("2) Edit one tag by name")
        print("3) Add a new tag (via Tag Explorer search)")
        print("4) Save INCAR to file")
        print("5) Back to main menu")
        ch = ask("Choose", "1").strip()

        if ch == "1":
            review_all()
        elif ch == "2":
            t = ask("Enter tag name", "").strip().upper()
            if not t:
                continue
            if t not in state.tags:
                if ask_yes_no(f"{t} not present. Add it?", True):
                    # Use Tag Explorer-like behavior: get wiki info and prompt
                    info = get_tag_info_for_tag(t, cache, online, options_db)
                    v = prompt_value_for_tag(info)
                    state.set(t, v)
                continue
            info = get_tag_info_for_tag(t, cache, online, options_db)
            action, val = prompt_value_for_existing_tag(t, state.tags.get(t, ""), info, local_hints)
            if action == "delete":
                state.delete(t)
            elif action == "set" and val is not None:
                state.set(t, val, state.comments.get(t, ""))
        elif ch == "3":
            tag_explorer(state, cache, online, options_db)
        elif ch == "4":
            out = Path(ask("Output INCAR path", str(incar_path))).expanduser()
            if out.exists() and ask_yes_no("File exists. Create .bak backup?", True):
                try:
                    bak = out.with_suffix(out.suffix + ".bak")
                    bak.write_text(out.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
                    print(f"Backup written: {bak}")
                except Exception as e:
                    print(f"Backup failed: {e}")
            save_mode = choose(
                "Save format",
                [
                    ("Preserve original INCAR formatting (recommended)", "PRESERVE", "Update values in-place; keep headers/blank lines/comments/ordering"),
                    ("Write clean INCAR (script format) + INCAR.annotated", "CLEAN", "Rewrite as canonical 'TAG = value' file (may reorder/remove headings)"),
                ],
                default_index=0,
            )

            if save_mode == "PRESERVE":
                try:
                    write_incar_preserving_format(incar_path, state, out)
                    print(f"Wrote (preserved): {out}")
                except Exception as e:
                    print(f"Preserve-format write failed: {e}")
                    print("Falling back to clean writer...")
                    write_incar_files(state, out)
                    print(f"Wrote: {out} and {out}.annotated")
            else:
                write_incar_files(state, out)
                print(f"Wrote: {out} and {out}.annotated")
        elif ch == "5":
            break
        else:
            print("Unknown choice.")


def workflow_manager_interactive() -> None:
    """
    Combined workflow wizard + runner entry point.
    - Create a NEW workflow (bulk/slab; pressure series; selected steps; SOC policy) and optionally run it
    - Or open an EXISTING workflow and continue/extend it from previous results
    """
    print(hr("="))
    print("Workflow manager (create / continue / extend / run)")
    print(hr("="))

    action = choose(
        "What do you want to do?",
        [
            ("Create NEW workflow (generate folders + INCAR/KPOINTS/run.sh)", "NEW", ""),
            ("Open EXISTING workflow (runner: prepare/run/VASPKIT/py4vasp/extend)", "OPEN", ""),
        ],
        default_index=0,
    )

    if action == "NEW":
        out_root = workflow_wizard_generalized()
        if out_root and ask_yes_no("Open the workflow runner now?", True):
            workflow_runner_interactive(root=out_root)
        return

    # OPEN
    workflow_runner_interactive(root=None)


def main_menu(state: IncarState, cache: Cache, online: bool, ai: AiSession, options_db: Dict[str, Any], options_db_path: Path) -> None:
    while True:
        print(hr("="))
        print("VASP INCAR All-in-One Builder (workflow wizard + wiki options + AI)")
        print(hr("="))
        print(f"Active INCAR tags: {len(state.tags)}")
        print(f"Wiki cache tags:   {len(cache.tags)} {'(online)' if online else '(offline)'}")
        print("")
        print("1) Workflow manager (NEW/OPEN): bulk/slab; relax/SCF/DOS/BAND/OPTICS/WANNIER; pressure series; SOC/MBJ policy")
        print("2) Tag Explorer (search VASP wiki tags and add to current INCAR)")
        print("3) Build/export options DB (Value→Meaning) for ALL tags")
        print("4) Ask AI assistant about current INCAR (OpenAI API)")
        print("5) Run VASPKIT (launch in chosen directory)")
        print("6) Load/edit an existing INCAR (suggest options from wiki/options DB/local)")
        print("11) Workflow runner (step-by-step: prepare → run → VASPKIT → py4vasp plots)")
        print("7) Show current INCAR tags")
        print("8) Delete a tag")
        print("9) Write current INCAR + INCAR.annotated")
        print("10) Reset current INCAR (incar.init)")
        print("0) Quit")
        ch = ask("Choose", "1").strip()

        if ch == "1":
            workflow_manager_interactive()
        elif ch == "2":
            tag_explorer(state, cache, online, options_db)
        elif ch == "3":
            if not online:
                print("Cannot build options DB while offline. Run without --offline.")
            else:
                outp = Path(ask("Options DB output path", str(options_db_path))).expanduser()
                delay = ask_float("Delay between wiki requests (seconds)", 0.2)
                max_tables = ask_int("Max tables per tag page (0 = all)", 0, minv=0)
                force = ask_yes_no("Force rebuild (ignore existing entries)?", False)
                mt = None if max_tables == 0 else max_tables
                build_options_db_for_all_tags(
                    cache.tags,
                    outp,
                    delay_s=delay,
                    force=force,
                    max_tables=(mt if mt is not None else 0),
                )
                options_db.clear()
                options_db.update(load_options_db(outp))
                options_db_path = outp
        elif ch == "4":
            ask_ai_about_incar(state, ai)
        elif ch == "5":
            run_vaspkit_interactive()
        elif ch == "6":
            incar_editor_flow(state, cache, online, options_db)
        elif ch == "11":
            workflow_runner_interactive()
        elif ch == "7":
            show_incar(state)
        elif ch == "8":
            delete_tag_interactive(state)
        elif ch == "9":
            outdir = ask("Write INCAR to directory", ".")
            outp = Path(outdir).expanduser() / "INCAR"
            write_incar_files(state, outp)
            print(f"Wrote: {outp} and {outp}.annotated")
        elif ch == "10":
            if ask_yes_no("Clear all current INCAR tags?", False):
                state.tags.clear()
                state.comments.clear()
                print("Cleared current INCAR (incar.init).")

        elif ch in ("0", "q", "quit", "exit"):
            return
        else:
            print("Unknown choice.")

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="All-in-one interactive VASP INCAR builder: single INCAR (structure optimization) + workflow generator + VASP-wiki tag explorer/options DB + optional AI.")
    ap.add_argument("--cache-path", default=str(CACHE_PATH_DEFAULT), help="Cache file for tag list and tag help.")
    ap.add_argument("--offline", action="store_true", help="Do not attempt any internet access.")
    ap.add_argument("--refresh-cache", action="store_true", help="Refresh tag list from VASP wiki and exit.")
    ap.add_argument("--options-db-path", default=str(OPTIONS_DB_PATH_DEFAULT), help="JSON file storing auto-detected Value→Meaning options for tags.")
    ap.add_argument("--build-options-db", action="store_true", help="Build/refresh the options DB for all tags (requires internet) and exit.")
    ap.add_argument("--options-db-delay", type=float, default=0.8, help="Delay between wiki requests when building options DB.")
    ap.add_argument("--options-db-force", action="store_true", help="Force re-fetch tags when building options DB.")
    ap.add_argument("--options-db-max-tables", type=int, default=10, help="Max wikitables to scan per page when building options DB (0=all).")
    args = ap.parse_args(argv)

    cache_path = Path(args.cache_path)
    cache = load_cache(cache_path)

    online = (not args.offline)
    if online:
        if (not cache.tags) or cache_is_stale(cache):
            try:
                cache.tags = fetch_all_incar_tag_titles()
                cache.fetched_at = time.time()
                save_cache(cache_path, cache)
            except Exception as e:
                print(f"WARNING: Could not refresh tag list from VASP wiki: {e}")
                print("Proceeding offline with cache.")
                online = False

    if args.refresh_cache:
        if not online:
            print("Cannot refresh cache: offline or wiki unreachable.")
            return 2
        save_cache(cache_path, cache)
        print(f"Cache refreshed: {len(cache.tags)} tags saved to {cache_path}")
        return 0

    # Load options DB (Value→Meaning) if present
    options_db_path = Path(args.options_db_path).expanduser()
    options_db = load_options_db(options_db_path)

    if args.build_options_db:
        if not online:
            print('Cannot build options DB while offline. Run without --offline.')
            return 2
        mt = None if int(args.options_db_max_tables) == 0 else int(args.options_db_max_tables)
        build_options_db_for_all_tags(cache.tags, options_db_path, delay_s=float(args.options_db_delay), force=bool(args.options_db_force), max_tables=(mt if mt is not None else 0))
        return 0

    # AI session defaults; allow env override
    ai = AiSession()
    ai.model = os.environ.get("OPENAI_MODEL", ai.model)

    # Single active INCAR state (you can still edit it / write it)
    state = IncarState()
    main_menu(state, cache, online, ai, options_db, options_db_path)

    save_cache(cache_path, cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
