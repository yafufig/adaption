#!/usr/bin/env python3
"""Build a draft PDF of preprint v3 from the markdown sections.

Usage:  python manuscript/build_preprint.py [--no-pdf]

Output: manuscript/build/preprint-v3-draft.html and .pdf (Chrome headless).
The section files are read only; nothing in them is modified.
Requires: `markdown` (pip install markdown); optional `pypdf` for a page count.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
BIB = HERE / "references-preprint-v3.bib"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

TITLE = ("How many people is a language model worth? Exchange rates between "
         "pretrained knowledge and survey data, their scaling, and the crossover point")
STATUS = "Draft — exploratory results on open data; confirmatory section pending (sealed IPIP-5)"

# Ordered parts: ("file", path) or ("md", literal markdown)
PARTS = [
    ("md", "## Abstract\n\n*[to be written after the confirmatory analysis]*\n"),
    ("file", HERE / "preprint-v3-S1-S2.md"),
    ("file", HERE / "preprint-v3-S3-design.md"),
    ("file", HERE / "preprint-v3-S4-exploratory.md"),
    ("md", "## 5 Confirmatory results on IPIP-5\n\n*[pending the user's decision to "
           "unseal after the 2026-12-06 15:00 cutoff]*\n"),
    ("file", HERE / "preprint-v3-S6-discussion.md"),
    ("refs", None),
    ("file", HERE / "preprint-v3-appendix-B-images.md"),
]

# --------------------------------------------------------------------------- BibTeX

_ACCENTS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303",
            "=": "\u0304", ".": "\u0307", "u": "\u0306", "v": "\u030c", "H": "\u030b",
            "c": "\u0327", "k": "\u0328", "r": "\u030a"}
_SPECIAL = {r"\i": "ı", r"\j": "ȷ", r"\ss": "ß", r"\o": "ø", r"\O": "Ø", r"\ae": "æ",
            r"\AE": "Æ", r"\l": "ł", r"\L": "Ł", r"\aa": "å", r"\AA": "Å", r"\oe": "œ"}


def delatex(s: str) -> str:
    """Convert the LaTeX escapes used in the .bib to Unicode plain text."""
    s = s.replace("``", "\u201c").replace("''", "\u201d")
    s = s.replace("---", "\u2014").replace("--", "\u2013")
    s = re.sub(r"\\([&%$#_])", r"\1", s)
    s = s.replace("~", "\u00a0") if not re.search(r"\\~", s) else s

    def acc(m: re.Match) -> str:
        cmd, arg = m.group(1), m.group(2) or m.group(3)
        base = {"\\i": "i", "\\j": "j"}.get(arg, arg)
        return unicodedata.normalize("NFC", base + _ACCENTS[cmd])

    # {\'e}, \'{e}, \'e, {\'\i}
    acc_re = r"\\([\'`^\"~=.uvHckr])\s*(?:\{(\\?[A-Za-z])\}|(\\i|\\j|[A-Za-z]))"
    for _ in range(2):
        s = re.sub(acc_re, acc, s)
    for k, v in _SPECIAL.items():
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", v, s)
    s = re.sub(r"\\(emph|textit|textbf|mathrm|text)\{([^{}]*)\}", r"\2", s)
    s = s.replace("{", "").replace("}", "")
    s = s.replace("~", "\u00a0")
    return re.sub(r"\s+", " ", s).strip()


def parse_bib(path: Path) -> dict[str, dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    entries: dict[str, dict[str, str]] = {}
    i = 0
    while True:
        m = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,").search(text, i)
        if not m:
            break
        etype, key = m.group(1).lower(), m.group(2)
        j, depth = m.end(), 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        body = text[m.end():j - 1]
        i = j
        if etype in ("comment", "string", "preamble"):
            continue
        fields: dict[str, str] = {"ENTRYTYPE": etype}
        k = 0
        fre = re.compile(r"\s*,?\s*([A-Za-z_-]+)\s*=\s*")
        while k < len(body):
            fm = fre.match(body, k)
            if not fm:
                break
            name, k = fm.group(1).lower(), fm.end()
            if k < len(body) and body[k] == "{":
                d, s0 = 0, k
                while k < len(body):
                    d += {"{": 1, "}": -1}.get(body[k], 0)
                    k += 1
                    if d == 0:
                        break
                val = body[s0 + 1:k - 1]
            elif k < len(body) and body[k] == '"':
                e = body.index('"', k + 1)
                val, k = body[k + 1:e], e + 1
            else:
                vm = re.match(r"[^,]+", body[k:])
                val = vm.group(0) if vm else ""
                k += len(val)
            fields[name] = val.strip()
        entries[key] = fields
    return entries


def split_authors(raw: str) -> list[str]:
    out, depth, cur, i = [], 0, "", 0
    while i < len(raw):
        c = raw[i]
        depth += {"{": 1, "}": -1}.get(c, 0)
        if depth == 0 and raw[i:i + 5].lower() == " and ":
            out.append(cur.strip())
            cur, i = "", i + 5
            continue
        cur += c
        i += 1
    if cur.strip():
        out.append(cur.strip())
    return out


def name_parts(a: str) -> tuple[str, str]:
    """Return (last, initials) in plain text."""
    a = a.strip()
    if a.startswith("{") and a.endswith("}") and "," not in a:   # corporate author
        return delatex(a), ""
    if "," in a:
        last, first = a.split(",", 1)
    else:
        toks = a.split()
        last, first = toks[-1], " ".join(toks[:-1])
    last, first = delatex(last), delatex(first)
    inits = []
    for tok in re.split(r"\s+", first.strip()):
        if not tok:
            continue
        parts = tok.split("-")
        inits.append("-".join(p[0] + "." for p in parts if p and p[0].isalpha()) or tok)
    return last, " ".join(inits)


class Bib:
    def __init__(self, entries):
        self.e = entries
        self.cited: list[str] = []
        self.unknown: list[str] = []
        self._suffix: dict[str, str] = {}

    def year(self, k):
        return delatex(self.e[k].get("year", "n.d."))

    def lastnames(self, k):
        return [name_parts(a)[0] for a in split_authors(self.e[k].get("author", "Anon."))]

    def label(self, k):
        ln = self.lastnames(k)
        if len(ln) == 1:
            return ln[0]
        if len(ln) == 2:
            return f"{ln[0]} & {ln[1]}"
        return f"{ln[0]} et al."

    def compute_suffixes(self):
        groups: dict[tuple, list[str]] = {}
        for k in self.e:
            groups.setdefault((self.label(k), self.year(k)), []).append(k)
        for ks in groups.values():
            if len(ks) > 1:
                for n, k in enumerate(sorted(ks, key=lambda x: delatex(self.e[x].get("title", "")))):
                    self._suffix[k] = "abcdefghij"[n]

    def yr(self, k):
        return self.year(k) + self._suffix.get(k, "")

    def use(self, k) -> bool:
        if k not in self.e:
            if k not in self.unknown:
                self.unknown.append(k)
            return False
        if k not in self.cited:
            self.cited.append(k)
        return True

    # ---- reference list (APA-like)
    def authors_apa(self, k):
        names = []
        for a in split_authors(self.e[k].get("author", "")):
            last, ini = name_parts(a)
            names.append(f"{last}, {ini}" if ini else last)
        if not names:
            return ""
        if len(names) == 1:
            return names[0]
        if len(names) > 20:
            names = names[:19] + ["…", names[-1]]
            return ", ".join(names[:-1]) + " " + names[-1]
        return ", ".join(names[:-1]) + ", & " + names[-1]

    def reference_html(self, k):
        f = self.e[k]
        g = lambda n: delatex(f[n]) if f.get(n) else ""
        esc = html.escape
        au = self.authors_apa(k)
        title = g("title").rstrip(".")
        parts = [f"{esc(au)} ({esc(self.yr(k))}). "]
        et = f["ENTRYTYPE"]
        pages = g("pages")
        if et == "article":
            parts.append(f"{esc(title)}. ")
            venue = f"<i>{esc(g('journal'))}</i>" if g("journal") else ""
            if g("volume"):
                venue += f", <i>{esc(g('volume'))}</i>"
                if g("number"):
                    venue += f"({esc(g('number'))})"
            if pages:
                venue += f", {esc(pages)}"
            if venue:
                parts.append(venue + ". ")
        elif et in ("inproceedings", "incollection", "conference"):
            parts.append(f"{esc(title)}. ")
            if g("booktitle"):
                bt = f"In <i>{esc(g('booktitle'))}</i>"
                extra = []
                if g("volume"):
                    extra.append(f"Vol. {esc(g('volume'))}")
                if pages:
                    extra.append(f"pp. {esc(pages)}")
                if extra:
                    bt += f" ({', '.join(extra)})"
                parts.append(bt + ". ")
            if g("publisher"):
                parts.append(f"{esc(g('publisher'))}. ")
        else:  # misc, book, techreport, ...
            parts.append(f"<i>{esc(title)}</i>. ")
            if g("howpublished"):
                parts.append(f"{esc(g('howpublished'))}. ")
            elif f.get("eprint") and "arxiv" in f.get("archiveprefix", "arxiv").lower():
                parts.append(f"arXiv:{esc(g('eprint'))}. ")
            elif g("publisher"):
                parts.append(f"{esc(g('publisher'))}. ")
        doi = f.get("doi", "").strip()
        if doi:
            doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)
            u = "https://doi.org/" + doi
            parts.append(f'<a href="{esc(u)}">{esc(u)}</a>')
        elif f.get("url"):
            u = f["url"].strip()
            parts.append(f'<a href="{esc(u)}">{esc(u)}</a>')
        return "".join(parts).strip()

    def references_md(self):
        keys = sorted(self.cited, key=lambda k: (
            unicodedata.normalize("NFKD", self.authors_apa(k)).encode("ascii", "ignore").decode().lower(),
            self.yr(k)))
        items = "\n".join(f'<p class="ref" id="ref-{k}">{self.reference_html(k)}</p>' for k in keys)
        return f"## References\n\n<div class=\"references\">\n{items}\n</div>\n"


# --------------------------------------------------------------------------- citations

KEY = r"[A-Za-z][A-Za-z0-9_:.\-]*[A-Za-z0-9]"
BRACKET = re.compile(r"\[([^\[\]]*?-?@" + KEY + r"[^\[\]]*?)\](?!\()")
BARE = re.compile(r"(?<![\w@\[/.])@(" + KEY + r")")


def render_bracket(bib: Bib, m: re.Match) -> str:
    out = []
    for chunk in m.group(1).split(";"):
        chunk = chunk.strip()
        cm = re.match(r"^(.*?)(-?)@(" + KEY + r")(.*)$", chunk)
        if not cm:
            out.append(chunk)
            continue
        pre, suppress, key, post = cm.groups()
        post = post.strip()
        if not bib.use(key):
            out.append(f"{pre}[?{key}]{(' ' + post) if post else ''}".strip())
            continue
        s = bib.yr(key) if suppress else f"{bib.label(key)} {bib.yr(key)}"
        if post:
            s += post if post.startswith(",") else ", " + post
        out.append((pre + s).strip())
    return "(" + "; ".join(out) + ")"


def render_bare(bib: Bib, m: re.Match) -> str:
    key = m.group(1)
    if not bib.use(key):
        return f"[?{key}]"
    return f"{bib.label(key)} ({bib.yr(key)})"


def process_citations(text: str, bib: Bib) -> str:
    # protect code spans / fenced blocks
    stash: list[str] = []

    def keep(m):
        stash.append(m.group(0))
        return f"\x00{len(stash) - 1}\x00"

    text = re.sub(r"```.*?```", keep, text, flags=re.S)
    text = re.sub(r"`[^`\n]*`", keep, text)
    text = BRACKET.sub(lambda m: render_bracket(bib, m), text)
    text = BARE.sub(lambda m: render_bare(bib, m), text)
    return re.sub(r"\x00(\d+)\x00", lambda m: stash[int(m.group(1))], text)


# --------------------------------------------------------------------------- images

def fix_images(text: str, src_dir: Path, missing: list[str], found: list[str]) -> str:
    def repl(m):
        alt, target = m.group(1), m.group(2).strip()
        url, rest = (target.split(None, 1) + [""])[:2]
        url = url.strip("<>")
        if re.match(r"^[a-z]+://", url):
            return m.group(0)
        p = (src_dir / url).resolve()
        (found if p.exists() else missing).append(str(p))
        new = p.as_uri()
        return f"![{alt}]({new}{(' ' + rest) if rest else ''})"

    return re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl, text)


# --------------------------------------------------------------------------- CSS

CSS = r"""
@page { size: A4; margin: 2cm; }
:root { color-scheme: light; }
html { background: #fff; }
body { font-family: "Charter", "Georgia", "Times New Roman", "Noto Serif", serif;
       font-size: 11pt; line-height: 1.38; color: #111; background: #fff; margin: 0;
       text-align: justify; hyphens: auto; -webkit-hyphens: auto; }
.titleblock { text-align: center; margin: 0 0 1.6em; }
.titleblock h1 { font-size: 17pt; line-height: 1.25; margin: 0 0 .5em; text-align: center; }
.titleblock .status { font-style: italic; color: #8a1c1c; margin: .3em 0; }
.titleblock .date { color: #444; }
h1, h2, h3, h4 { font-family: inherit; text-align: left; line-height: 1.25;
       break-after: avoid; page-break-after: avoid; break-inside: avoid; }
h2 { font-size: 14pt; margin: 1.4em 0 .5em; }
h3 { font-size: 12pt; margin: 1.1em 0 .4em; }
h4 { font-size: 11pt; margin: 1em 0 .3em; font-style: italic; }
p { margin: 0 0 .6em; orphans: 3; widows: 3; }
a { color: #1a4c8b; text-decoration: none; word-break: break-all; }
code { font-family: "Menlo", "Consolas", monospace; font-size: 9pt; }
pre { font-size: 8.5pt; white-space: pre-wrap; break-inside: avoid; }
table { border-collapse: collapse; margin: .3em auto 1em; font-size: 8.5pt; line-height: 1.22;
        border-top: 1.2pt solid #000; border-bottom: 1.2pt solid #000;
        break-inside: avoid; page-break-inside: avoid; text-align: left; max-width: 100%;
        hyphens: manual; -webkit-hyphens: manual; }
thead { display: table-header-group; }
thead th { border-bottom: .7pt solid #000; }
th, td { padding: 2pt 4pt; vertical-align: top; }
tr { break-inside: avoid; page-break-inside: avoid; }
tbody tr + tr td { border-top: .3pt solid #ccc; }
.tblock, .fblock { break-inside: avoid; page-break-inside: avoid; margin: 1em 0; }
.tblock.long, .tblock.long table { break-inside: auto; page-break-inside: auto; }
p.caption { font-size: 9.5pt; line-height: 1.3; margin: 0 0 .3em; text-align: left;
        break-after: avoid; page-break-after: avoid; }
.fblock p.caption { margin-top: .3em; }
img { max-width: 100%; height: auto; display: block; margin: .6em auto; }
.fblock p:first-child { text-align: center; margin: 0; }
figure { break-inside: avoid; page-break-inside: avoid; margin: 1em 0; }
blockquote { margin: .6em 1.5em; color: #333; }
ul, ol { margin: 0 0 .6em; padding-left: 1.6em; }
li { margin: .15em 0; }
.references p.ref { padding-left: 2em; text-indent: -2em; margin: 0 0 .45em;
        text-align: left; font-size: 10pt; break-inside: avoid; }
.placeholder { color: #8a1c1c; }
"""


# --------------------------------------------------------------------------- build

def strip_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)


def ensure_blank_before_tables(text: str) -> str:
    """Python-Markdown needs a blank line before a pipe table."""
    lines, out = text.split("\n"), []
    for i, ln in enumerate(lines):
        if (ln.lstrip().startswith("|") and out and out[-1].strip()
                and not out[-1].lstrip().startswith("|")):
            out.append("")
        out.append(ln)
    return "\n".join(out)


LONG_TABLE_ROWS = 16   # longer tables may break across pages (header row repeats)


def group_floats(h: str) -> str:
    """Keep table captions with their tables and figure images with their captions."""
    def tbl(m):
        cap, table = m.group(1) or "", m.group(2)
        rows = table.count("<tr")
        cls = "tblock long" if rows > LONG_TABLE_ROWS else "tblock"
        cap = cap.replace("<p>", '<p class="caption">', 1) if cap else ""
        return f'<div class="{cls}">{cap}{table}</div>'

    h = re.sub(r"(<p><strong>Table [^<]*</strong>.*?</p>\s*)?(<table>.*?</table>)", tbl, h, flags=re.S)
    def fig(m):
        cap = (m.group(2) or "").replace("<p>", '<p class="caption">', 1)
        return f'<div class="fblock">{m.group(1)}{cap}</div>'

    return re.sub(r"(<p>\s*<img [^>]*>\s*</p>)\s*(<p><strong>Figure [^<]*</strong>.*?</p>)?",
                  fig, h, flags=re.S)


def build(make_pdf: bool = True) -> dict:
    bib = Bib(parse_bib(BIB))
    bib.compute_suffixes()
    missing_imgs, found_imgs = [], []
    chunks: list[str | None] = []
    for kind, val in PARTS:
        if kind == "file":
            t = strip_comments(val.read_text(encoding="utf-8"))
            t = fix_images(t, val.parent, missing_imgs, found_imgs)
            t = process_citations(t, bib)
            chunks.append(ensure_blank_before_tables(t))
        elif kind == "md":
            chunks.append(val)
        else:
            chunks.append(None)  # references placeholder (filled after all citations seen)
    refs = bib.references_md()
    body_md = "\n\n".join(refs if c is None else c for c in chunks)

    md = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists", "attr_list"])
    body_html = group_floats(md.convert(body_md))

    today = dt.date.today().isoformat()
    head = (f'<div class="titleblock"><h1>{html.escape(TITLE)}</h1>'
            f'<p class="status">{html.escape(STATUS)}</p>'
            f'<p class="date">{today}</p></div>')
    doc = ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
           f"<title>Preprint v3 draft</title><style>{CSS}</style></head>"
           f"<body>{head}\n{body_html}\n</body></html>\n")

    BUILD.mkdir(exist_ok=True)
    out_html = BUILD / "preprint-v3-draft.html"
    out_pdf = BUILD / "preprint-v3-draft.pdf"
    out_html.write_text(doc, encoding="utf-8")

    report = {"html": str(out_html), "cited": len(bib.cited), "unknown_keys": bib.unknown,
              "images_found": found_imgs, "images_missing": missing_imgs}
    if make_pdf:
        with tempfile.TemporaryDirectory(prefix="chrome-preprint-") as prof:
            cmd = [CHROME, "--headless=new", "--disable-gpu", "--disable-extensions",
                   "--no-first-run", "--no-default-browser-check", f"--user-data-dir={prof}",
                   "--allow-file-access-from-files", "--run-all-compositor-stages-before-draw",
                   "--virtual-time-budget=10000", "--no-pdf-header-footer",
                   f"--print-to-pdf={out_pdf}", out_html.as_uri()]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode != 0 or not out_pdf.exists():
                print(r.stderr[-2000:], file=sys.stderr)
                raise SystemExit("Chrome failed to print PDF")
        report["pdf"] = str(out_pdf)
        try:
            from pypdf import PdfReader
            report["pages"] = len(PdfReader(str(out_pdf)).pages)
        except Exception:
            try:
                o = subprocess.run(["mdls", "-name", "kMDItemNumberOfPages", str(out_pdf)],
                                   capture_output=True, text=True).stdout
                report["pages"] = o.strip()
            except Exception:
                report["pages"] = "?"
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-pdf", action="store_true", help="write HTML only")
    a = ap.parse_args()
    r = build(make_pdf=not a.no_pdf)
    print(f"HTML: {r['html']}")
    if "pdf" in r:
        print(f"PDF:  {r['pdf']}  ({r.get('pages')} pages)")
    print(f"Cited references: {r['cited']}")
    print(f"Images found: {len(r['images_found'])}")
    for p in r["images_missing"]:
        print(f"  MISSING image: {p}")
    if r["unknown_keys"]:
        print("Unresolved citation keys: " + ", ".join(r["unknown_keys"]))
    else:
        print("Unresolved citation keys: none")
    return 1 if r["images_missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
