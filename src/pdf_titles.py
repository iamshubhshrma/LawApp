"""Recover marginal-note titles from the official statute PDFs.

The CSV exports carry no titles for the BNS and only run-on titles for the
Constitution. The official PDFs print the titles as marginal notes in a narrow
left column, which text extraction returns as short wrapped fragments detached
from the sections they label.

Position restores the link. Marginal notes sit at a fixed x offset, section
numbers at another, and a note's baseline aligns with its section's to within a
couple of points - so notes are matched to sections geometrically rather than by
guessing at document order.

    python -m src.pdf_titles "data/THE BHARATIYA NYAYA SANHITA.pdf" --source bns
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

# The statute is typeset with mirrored margins: notes sit in a narrow column on
# the left of even pages and on the right of odd ones. Body text lies between.
MARGIN_X_MAX = 220.0
MARGIN_X_MIN_RIGHT = 990.0
# Vertical gap separating one wrapped marginal note from the next. Within a note
# lines are ~18-20pt apart; between notes the gap is 38pt or more.
BLOCK_GAP = 26.0
# How far a note's baseline may sit from its section's before we refuse to pair.
MATCH_TOLERANCE = 12.0

_SECTION_NUM_RE = re.compile(r"^(\d{1,3})\s*\.\s*$")
_SECTION_INLINE_RE = re.compile(r"^(\d{1,3})\s*\.\s*\(?\d?\)?\s*[A-Z(]")


def _page_runs(page) -> list[tuple[float, float, str]]:
    runs: list[tuple[float, float, str]] = []

    def visitor(text, cm, tm, font_dict, font_size):
        stripped = text.strip()
        if stripped:
            runs.append((round(tm[4], 1), round(tm[5], 1), stripped))

    page.extract_text(visitor_text=visitor)
    return runs


def _margin_blocks(runs: list[tuple[float, float, str]]) -> list[tuple[float, str]]:
    """Group wrapped marginal-note fragments into whole notes.

    Returns (anchor_y, note) where anchor_y is the block's minimum y — the
    coordinate that aligns with the section number.
    """
    margin = sorted(
        ((x, y, t) for x, y, t in runs
         if (x < MARGIN_X_MAX or x > MARGIN_X_MIN_RIGHT) and y > 0),
        key=lambda r: r[1],
    )
    blocks: list[tuple[float, str]] = []
    current: list[tuple[float, str]] = []

    for _, y, text in margin:
        if current and y - current[-1][0] > BLOCK_GAP:
            blocks.append(_finish(current))
            current = []
        current.append((y, text))
    if current:
        blocks.append(_finish(current))
    return blocks


_PRINTER_MARK_RE = re.compile(r"^[A-Z0-9][A-Z0-9\s\-—()/.]*$")


def _is_furniture(note: str) -> bool:
    """Reject printer's marks like 'MGIPMRND-531GI(S3)-25-12-2023'."""
    if not re.search(r"[a-z]", note):
        return True
    if _PRINTER_MARK_RE.match(note):
        return True
    if len(re.sub(r"[^A-Za-z]", "", note)) < 3:
        return True
    return False


def _finish(lines: list[tuple[float, str]]) -> tuple[float, str]:
    anchor = min(y for y, _ in lines)
    note = " ".join(text for _, text in sorted(lines, key=lambda r: r[0]))
    note = re.sub(r"\s+", " ", note).strip().rstrip(".").strip()
    return anchor, note


def _section_anchors(runs: list[tuple[float, float, str]]) -> list[tuple[float, str]]:
    """Find (y, section_number) for section numbers printed in the body column."""
    anchors: list[tuple[float, str]] = []
    for x, y, text in runs:
        if x < MARGIN_X_MAX or x > MARGIN_X_MIN_RIGHT or y <= 0:
            continue
        match = _SECTION_NUM_RE.match(text) or _SECTION_INLINE_RE.match(text)
        if match:
            anchors.append((y, match.group(1)))
    return anchors


def extract_titles(pdf_path: Path, valid: set[str] | None = None) -> tuple[dict[str, str], dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    titles: dict[str, str] = {}
    collisions: dict[str, set[str]] = defaultdict(set)
    unmatched = 0

    for page in reader.pages:
        runs = _page_runs(page)
        blocks = _margin_blocks(runs)
        anchors = _section_anchors(runs)
        if not blocks or not anchors:
            continue

        for anchor_y, note in blocks:
            if not note or len(note) < 3 or _is_furniture(note):
                continue
            best, best_gap = None, MATCH_TOLERANCE
            for section_y, number in anchors:
                gap = abs(section_y - anchor_y)
                if gap < best_gap:
                    best, best_gap = number, gap
            if best is None:
                unmatched += 1
                continue
            if valid is not None and best not in valid:
                unmatched += 1
                continue
            if best in titles and titles[best] != note:
                collisions[best].add(titles[best])
                collisions[best].add(note)
            titles[best] = note

    stats = {
        "pages": len(reader.pages),
        "titles": len(titles),
        "unmatched_notes": unmatched,
        "collisions": {k: sorted(v) for k, v in collisions.items()},
    }
    return titles, stats


# --- Table-of-contents extraction (Constitution) --------------------------

# In the Constitution PDF the article titles are listed in a table of contents:
# the article number sits in a narrow left gutter and the title to its right,
# wrapping onto continuation lines that carry no number.
TOC_NUMBER_X_MAX = 70.0
TOC_ENTRY_RE = re.compile(r"^(\d{1,3}[A-Z]*)\s*\.$")


def _lines(runs: list[tuple[float, float, str]]) -> list[tuple[float, list[tuple[float, str]]]]:
    """Group text runs into lines by y, ordered top-to-bottom (descending y)."""
    rows: dict[float, list[tuple[float, str]]] = defaultdict(list)
    for x, y, text in runs:
        rows[round(y, 0)].append((x, text))
    return [(y, sorted(rows[y], key=lambda r: r[0])) for y in sorted(rows, reverse=True)]


# An article's body is introduced by an em-dash after its title; contents
# entries never are. This separates the contents from the text that follows it.
_BODY_SHAPE_RE = re.compile(r"^\s*\d{1,3}[A-Z]*\.\s+.{3,}?\s*\.\s*[—–]", re.MULTILINE)


def find_first_body_page(pages: list[str]) -> int:
    """Index of the first page carrying article text rather than contents."""
    return next((i for i, text in enumerate(pages) if _BODY_SHAPE_RE.search(text)), len(pages))


def extract_toc_titles(pdf_path: Path, valid: set[str] | None = None) -> tuple[dict[str, str], dict]:
    """Read article titles from the PDF's table of contents.

    Scanning is stopped at the first page of the articles themselves. Beyond it
    lie numbered listings that look exactly like contents entries - the Ninth
    Schedule enumerates Acts as "232. The Maharashtra Land Revenue Code ..." -
    and reading those inflates the article set with entries that are not
    articles at all.
    """
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    page_texts = [page.extract_text() or "" for page in reader.pages]
    body_starts = find_first_body_page(page_texts)

    titles: dict[str, str] = {}
    toc_pages = 0

    for page in reader.pages[:body_starts]:
        runs = _page_runs(page)
        lines = _lines(runs)
        anchors = sum(
            1 for _, parts in lines
            if parts and parts[0][0] < TOC_NUMBER_X_MAX and TOC_ENTRY_RE.match(parts[0][1])
        )
        if anchors < 4:  # not a contents page
            continue
        toc_pages += 1

        current: str | None = None
        buffer: list[str] = []
        for _, parts in lines:
            head_x, head_text = parts[0]
            body = " ".join(text for _, text in parts)
            match = TOC_ENTRY_RE.match(head_text) if head_x < TOC_NUMBER_X_MAX else None
            if match:
                if current and current not in titles:
                    titles[current] = _clean_toc(" ".join(buffer))
                current = match.group(1).upper()
                buffer = [" ".join(text for _, text in parts[1:])]
            elif current and head_x < 200:
                buffer.append(body)
        if current and current not in titles:
            titles[current] = _clean_toc(" ".join(buffer))

    if valid is not None:
        titles = {k: v for k, v in titles.items() if k in valid}
    titles = {k: v for k, v in titles.items() if v and len(v) > 2}
    return titles, {"pages": len(reader.pages), "toc_pages": toc_pages,
                    "body_starts_page": body_starts + 1, "titles": len(titles),
                    "unmatched_notes": 0, "collisions": {}}


# Structural headings and bracketed "omitted" notes run into the next entry in
# the contents listing; cut the title at the first of them.
_TOC_CUTS = (
    re.compile(r"\s*\["),                                  # "[2A. ... Omitted.]"
    re.compile(r"\s+PART\s+[IVXLCDM]+\b"),                 # "PART II CITIZENSHIP"
    re.compile(r"\s+CHAPTER\s+[IVXLCDM]+\b"),
    re.compile(r"\s+THE\s+[A-Z]+\s+SCHEDULE\b"),
)


def _clean_toc(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    for pattern in _TOC_CUTS:
        match = pattern.search(text)
        if match:
            text = text[: match.start()]
    text = re.sub(r"[\s.]*\d{0,4}$", "", text)   # trailing page number / dot leaders
    text = text.replace(" ,", ",").strip(" .")
    return text[:200].strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Extract marginal-note titles from a statute PDF.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--source", required=True, help="Source key, e.g. bns or constitution")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--show", type=int, default=12)
    parser.add_argument("--mode", choices=("margin", "toc", "chapters"), default="margin",
                        help="margin: marginal notes (BNS). toc: table of contents "
                             "(Constitution). chapters: BNS section-to-chapter map.")
    args = parser.parse_args(argv)

    if args.mode == "chapters":
        mapping, stats = extract_bns_chapters(args.pdf)
        out = args.out or Path("data/titles") / f"{args.source}_chapters.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{args.pdf.name}: {stats['chapters']} chapters, "
              f"{stats['sections_mapped']} sections mapped -> {out}")
        for heading in stats["headings"]:
            print(f"    {heading}")
        return 0

    extractor = extract_toc_titles if args.mode == "toc" else extract_titles
    titles, stats = extractor(args.pdf)
    print(f"{args.pdf.name}: {stats['pages']} pages -> {stats['titles']} titles "
          f"({stats['unmatched_notes']} notes unmatched)")
    if stats["collisions"]:
        print(f"  {len(stats['collisions'])} section(s) matched more than one note:")
        for number, variants in list(stats["collisions"].items())[:5]:
            print(f"    {number}: {variants}")

    for number in sorted(titles, key=lambda n: int(re.match(r'\d+', n).group()))[: args.show]:
        print(f"    {number:>5}  {titles[number]!r}")

    out = args.out or Path("data/titles") / f"{args.source}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(titles, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  written to {out}")
    return 0




# --- Constitution body extraction ------------------------------------------

# An article opens with its number, its marginal title, and an em-dash:
#     21. Protection of life and personal liberty. —No person shall be ...
# Amended articles carry a footnote marker first ("2[21A. Right to education.—"),
# and page-foot footnotes imitate the same shape ("1. Subs. by the Constitution
# (First Amendment) Act, 1951, s. 3, ..."), so a bare regex mis-parses both. Each
# candidate is therefore validated against the authoritative title from the table
# of contents before it is accepted.
# The amendment marker preceding a heading is not always a bare "N[": it can
# carry asterisks ("3*[239A.") and private-use glyphs standing in for footnote
# symbols ("\uf02a\uf02a1[370."), both of which hid real articles.
_ARTICLE_START_RE = re.compile(
    r"(?:^|\n)\s*(?:[\d\s*\u2020\u2021\uf000-\uf0ff]{0,10}\[)?\s*"
    r"(\d{1,3}[A-Z]{0,2})\s*\.\s*([\s\S]{3,160}?)\s*\.?\s*[—–]"
)
# Text extraction splits the heading as "F" + newline + "IRST SCHEDULE". Matched
# case-sensitively and anchored on the article reference that follows it, so
# ordinary prose references ("the First Schedule") are not mistaken for the
# heading that ends the articles.
_SCHEDULES_RE = re.compile(
    r"\n\s*(?:\d{1,2}\s*\[)?\s*F?\s*IRST\s+SCHEDULE\s*\n?\s*\[Articles?\b"
)
# No article in the current text approaches this; a longer span means the parse
# ran past the end of the articles.
MAX_ARTICLE_CHARS = 15000
_TITLE_AGREEMENT_CHARS = 14


def _normalise_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _article_sort_key(number: str) -> tuple[int, str]:
    match = re.match(r"(\d+)([A-Z]*)", number)
    return (int(match.group(1)), match.group(2)) if match else (0, number)


def extract_constitution_articles(pdf_path: Path, titles: dict[str, str]
                                  ) -> tuple[dict[str, str], dict]:
    """Pull article bodies out of the Constitution PDF.

    ``titles`` is the table-of-contents mapping produced by extract_toc_titles;
    it supplies both the expected article set and the validation signal.
    """
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]

    first_body = find_first_body_page(pages)

    body = re.sub(r"[ \t]+", " ", "\n".join(pages[first_body:]))
    schedules = _SCHEDULES_RE.search(body)
    if schedules:
        body = body[: schedules.start()]

    order = sorted(titles, key=_article_sort_key)
    position = {number: index for index, number in enumerate(order)}

    # Collect candidates that agree with the contents listing, then keep those
    # that advance through the document in the order the contents gives.
    # Overlapping search: a title capture may run past the start of the next
    # article, and finditer would then never offer that article as a candidate.
    def candidates():
        cursor = 0
        while True:
            match = _ARTICLE_START_RE.search(body, cursor)
            if not match:
                return
            yield match
            cursor = match.start() + 1

    kept: list[tuple[str, int, int]] = []
    furthest = -1
    for match in candidates():
        number = match.group(1).upper()
        index = position.get(number)
        if index is None or index <= furthest:
            continue
        found, expected = _normalise_title(match.group(2)), _normalise_title(titles[number])
        head = _TITLE_AGREEMENT_CHARS
        agrees = bool(found and expected) and (
            expected.startswith(found[:head]) or found.startswith(expected[:head])
        )
        # A few contents entries carry the neighbouring article's title, so title
        # agreement alone loses real articles. Accept a disagreeing candidate only
        # when it is exactly the next article the contents expects - number plus
        # position is strong enough on its own, and a stray footnote will not sit
        # at precisely the next index.
        if not agrees and index != furthest + 1:
            continue
        kept.append((number, match.start(), match.end()))
        furthest = index

    articles: dict[str, str] = {}
    truncated = 0
    for i, (number, _, content_start) in enumerate(kept):
        end = kept[i + 1][1] if i + 1 < len(kept) else len(body)
        text = re.sub(r"\n+", "\n", body[content_start:end]).strip()
        if len(text) > MAX_ARTICLE_CHARS:
            text = text[:MAX_ARTICLE_CHARS]
            truncated += 1
        if text:
            articles[number] = text

    stats = {
        "pages": len(pages),
        "first_body_page": first_body + 1,
        "toc_articles": len(order),
        "parsed": len(articles),
        "missing": [n for n in order if n not in articles],
        "truncated": truncated,
    }
    return articles, stats


# --- BNS chapter structure --------------------------------------------------

# The CSV export carries no chapter information, which leaves sections
# topically bare: "Section 173: Punishment for bribery" reads identically
# whether it sits in the elections chapter or the public-servants chapter. The
# PDF has the headings, and they are what tells the two apart.
_CHAPTER_RE = re.compile(r"CHAPTER\s*([IVXLCDM]+)\s*\n\s*([A-Z][A-Z ,'\-’()]{4,90})")
_BODY_SECTION_RE = re.compile(r"(?m)^\s*(\d{1,3})\s*\.")

# Extraction inserts stray spaces inside capitalised words ("RELA TING",
# "SA VINGS", "A TTEMPT"). Repair is deliberately conservative: only fragments
# that cannot stand alone as words are rejoined, so a heading can be fixed but
# never mangled. A general "join short fragments" rule produced "HUMANBODY" and
# "OFFALSE", which is worse than leaving the space in.
_BROKEN_FRAGMENTS = (
    "TTEMPT", "TING", "TIONS", "TION", "VINGS", "VY", "MENT", "MENTS",
    "NCE", "NCES", "SION", "SIONS", "TY", "LITY",
)
_CAPS_FRAGMENT_RE = re.compile(
    r"\b([A-Z]+)\s+(" + "|".join(_BROKEN_FRAGMENTS) + r")\b"
)


def _repair_caps_spacing(text: str) -> str:
    previous = None
    while previous != text:
        previous = text
        text = _CAPS_FRAGMENT_RE.sub(lambda m: m.group(1) + m.group(2), text)
    return text


def extract_bns_chapters(pdf_path: Path) -> tuple[dict[str, str], dict]:
    """Map each BNS section number to the chapter heading it falls under."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    mapping: dict[str, str] = {}
    chapters: list[str] = []
    current = ""

    for page in reader.pages:
        text = page.extract_text() or ""
        events: list[tuple[int, str, str]] = []
        for match in _CHAPTER_RE.finditer(text):
            title = _repair_caps_spacing(re.sub(r"\s+", " ", match.group(2)).strip(" ,"))
            events.append((match.start(), "chapter", f"CHAPTER {match.group(1)} — {title}"))
        for match in _BODY_SECTION_RE.finditer(text):
            events.append((match.start(), "section", match.group(1)))

        for _, kind, value in sorted(events):
            if kind == "chapter":
                current = value
                if value not in chapters:
                    chapters.append(value)
            elif current and value not in mapping:
                mapping[value] = current

    return mapping, {"chapters": len(chapters), "sections_mapped": len(mapping),
                     "headings": chapters}

if __name__ == "__main__":
    raise SystemExit(main())
