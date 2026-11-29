"""
pdf_parser.py  --  STEP 1: PDF -> clean text, one entry per page.

A PDF does not store paragraphs. It stores individual characters with x/y
positions, fonts and sizes. "Parsing" means rebuilding readable text from
those positions. We keep the page number with every page of text, because
that is what later lets EduAgent say "see page 7" instead of just asserting
an answer.

What this module handles, and why:
  * reading order and paragraphs  -> rebuilt from the vertical gaps between lines
  * section headings              -> detected from font size / bold, marked "# ..."
                                     (the chunker uses them to keep chunks on one topic)
  * tables (e.g. the timetable)   -> one self-contained line per row:
                                     "Day: Wednesday; 11:00-11:55: CS307 Compiler Design; ..."
                                     so a row still makes sense when it ends up in a
                                     chunk without the rest of the table
  * running headers and footers   -> lines repeated on most pages are removed
  * scanned pages (no text layer) -> reported, never silently skipped

Library: pdfplumber (pure Python, MIT licence, good at tables).
"""

import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

import pdfplumber

from . import config

BOLD_HINTS = ("bold", "black", "heavy", "semibold", "demi")
BULLET_START = re.compile(
    "^([\N{BULLET}\N{BLACK CIRCLE}\N{BLACK SMALL SQUARE}\N{TRIANGULAR BULLET}\N{HYPHEN BULLET}"
    "\N{EN DASH}*-]|\\(?[a-zA-Z0-9]{1,3}[.)])\\s"
)
EMPTY_CELL = {"", "-", "\N{EN DASH}", "\N{EM DASH}", "n/a", "na"}
# "ECE301: Control Systems" - a course title inside a one-column syllabus box
COURSE_TITLE = re.compile(r"^[A-Z]{2,4}\s?\d{3}[A-Z]?\s*:\s*\S")


# ======================================================================
# Small text helpers
# ======================================================================

def clean_text(text):
    """Normalise the odd characters PDFs contain (ligatures, soft hyphens...)."""
    text = unicodedata.normalize("NFKC", text)     # ligature glyphs -> letters, full-width -> normal
    text = text.replace("\N{SOFT HYPHEN}", "")
    text = text.replace("\N{NO-BREAK SPACE}", " ")
    # "(cid:127)" = a glyph the PDF gives no text for. At the start of a line it
    # is almost always a bullet symbol; anywhere else we cannot know, so drop it.
    text = re.sub(r"^\s*\(cid:\d+\)\s*", "- ", text)
    text = re.sub(r"\(cid:\d+\)", "", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _cell(value):
    return re.sub(r"\s+", " ", clean_text(str(value))) if value is not None else ""


def _is_bold(fontname):
    return any(hint in fontname.lower() for hint in BOLD_HINTS)


def _normalise_for_matching(line):
    """Page furniture differs only in its numbers ("Page 3", "Page 4")."""
    return re.sub(r"\d+", "#", line.lower()).strip()


# ======================================================================
# Tables
# ======================================================================

def _clean_rows(rows):
    rows = [[_cell(c) for c in row] for row in rows if row]
    return [row for row in rows if any(c.lower() not in EMPTY_CELL for c in row)]


def _filled(row):
    return [c for c in row if c.lower() not in EMPTY_CELL]


def split_table(rows):
    """Split cleaned rows into (caption, header, body).

    Real prospectus tables often start with a title row that spans the table
    ("Seventh Semester", "ECE101: Basics of Electrical & Electronic Circuits")
    above the actual column headers. A first row that fills at most half the
    columns, followed by a fuller row, is treated as such a caption.
    """
    if rows and len(rows[0]) == 1:
        return "", None, rows          # a one-column "table" is just boxed text
    captions = []
    while len(rows) >= 2:
        first, second = _filled(rows[0]), _filled(rows[1])
        if (1 <= len(first) <= max(1, len(rows[0]) // 2) and len(second) > len(first)
                and len(" ".join(first)) <= 100):          # a title, not a paragraph
            captions.append(" ".join(first))
            rows = rows[1:]
        else:
            break
    caption = " - ".join(captions)
    if len(rows) == 1:
        return caption, None, rows
    return caption, rows[0], rows[1:]


def boxed_text_lines(rows, title=""):
    """A one-column table is boxed text, e.g. a syllabus written as
        ECE301: Control Systems / 1. Introduction ... / RECOMMENDED BOOK(S) / 1. M. Gopal ...
    Every row after a course title is prefixed with it ("[ECE301: Control Systems] ..."),
    so a chunk that starts halfway through still says which course it is about.
    Returns (lines, title_still_open) - the title carries over to the next page.
    """
    lines = []
    for row in rows:
        text = " ".join(_filled(row))
        if not text:
            continue
        if COURSE_TITLE.match(text) and len(text) <= 100:
            title = text
            lines.append(text)
        else:
            lines.append(f"[{title}] {text}" if title else text)
    return lines, title


def rows_to_lines(caption, header, body):
    """One readable, self-contained line per row.

    Each row repeats the column headers, and the table's caption if it has one:
        "[Seventh Semester] Course Code: ECE498; Course Title: Minor Project; Credits: 3"
    A chunk may hold only part of a table, and this way every row still says
    what its values mean and which table it belongs to.
    """
    prefix = f"[{caption}] " if caption else ""
    lines = []
    for row in body:
        filled = _filled(row)
        if not filled:
            continue
        if header is None or (len(filled) == 1 and len(row) >= 3):
            lines.append(prefix + " | ".join(filled))     # no header, or a sub-heading row
            continue
        label, parts = "", []
        for i, value in enumerate(row):
            if value.lower() in EMPTY_CELL:
                continue
            name = header[i] if i < len(header) else ""
            if name and name.lower() not in EMPTY_CELL:
                parts.append(f"{name}: {value}")
            elif i == 0:
                label = value                            # e.g. a day name with a blank header
            else:
                parts.append(value)
        line = "; ".join(parts)
        if label:
            line = f"{label} - {line}" if line else label
        if line:
            lines.append(prefix + line)
    return lines


def table_to_lines(rows):
    """Turn a table (list of rows) into one readable line per row (see rows_to_lines)."""
    caption, header, body = split_table(_clean_rows(rows))
    return rows_to_lines(caption, header, body)


# ======================================================================
# One page -> a list of positioned elements (text lines and tables)
# ======================================================================

def _page_elements(page, extract_tables):
    """Return (elements, size_counts, number_of_tables, has_images).

    elements are tuples sorted top to bottom:
        (top, "table", [cleaned rows])
        (top, "line", {"text", "top", "bottom", "size", "bold"})
    size_counts counts characters per font size (to find the body-text size).
    """
    elements = []
    size_counts = Counter()
    text_area = page
    n_tables = 0

    if extract_tables:
        try:
            tables = page.find_tables()
        except Exception:                        # a malformed page should not stop the whole PDF
            tables = []
        for table in tables:
            rows = _clean_rows(table.extract())
            if rows:
                elements.append((table.bbox[1], "table", rows))
                n_tables += 1
            # remove the table's area so its words are not read twice
            # (strict=False: tolerate a table box that pokes slightly outside the page)
            text_area = text_area.outside_bbox(table.bbox, strict=False)

    for line in text_area.extract_text_lines(strip=True, return_chars=True):
        text = clean_text(line["text"])
        chars = [c for c in line["chars"] if c["text"].strip()]
        if not text or not chars:
            continue
        size = round(statistics.median(c["size"] for c in chars), 1)
        size_counts[size] += len(chars)
        elements.append((line["top"], "line", {
            "text": text, "top": line["top"], "bottom": line["bottom"], "size": size,
            "bold": all(_is_bold(c.get("fontname", "")) for c in chars),
        }))

    elements.sort(key=lambda e: e[0])
    return elements, size_counts, n_tables, bool(page.images)


def _body_size(size_counts):
    """The font size used by most characters in the document = body text."""
    total = sum(size_counts.values())
    running = 0
    for size in sorted(size_counts):
        running += size_counts[size]
        if running >= total / 2:
            return size
    return 0.0


def _is_heading(item, body_size):
    """A short line that is bold, or clearly bigger than the body text.

    Not bold needs 1.3x the body size: some documents set whole paragraphs a
    little larger (12 pt prose over 10 pt tables), and those are not headings.
    A heading also starts with a capital or a digit, not "(see ..." or "and ...".
    """
    text = item["text"]
    first_letter = next((ch for ch in text if ch.isalnum()), "")
    if len(text) > 120 or body_size <= 0 or not (first_letter.isupper() or first_letter.isdigit()):
        return False
    if item["bold"]:
        return item["size"] >= 1.12 * body_size or not text.endswith((".", ",", ";", ":"))
    return item["size"] >= 1.3 * body_size


# ======================================================================
# Running headers / footers
# ======================================================================

def _find_page_furniture(pages_lines):
    """Lines that repeat at the top or bottom of at least half the pages."""
    if len(pages_lines) < 3:
        return set()
    counts = Counter()
    for lines in pages_lines:
        edges = lines[:2] + lines[-2:]
        counts.update({_normalise_for_matching(line) for line in edges})
    needed = max(3, (len(pages_lines) + 1) // 2)
    return {line for line, n in counts.items() if n >= needed and line}


# ======================================================================
# Elements -> page text with paragraphs, headings and tables
# ======================================================================

def _join_lines(lines):
    text = lines[0]
    for line in lines[1:]:
        # "end-" + "semester" -> "end-semester" (keep the hyphen: most line-end
        # hyphens in prospectuses are real compound words, not word splits)
        text = text + line if text.endswith("-") else text + " " + line
    return text


def _build_page_text(elements, furniture, body_size, carried=None):
    """Return (page_text, table_to_carry).

    carried = (caption, header, number_of_columns) of a table that ended the
    previous page. If this page starts with a table of the same width and no
    caption of its own, it is treated as the continuation of that table, so its
    rows keep the right column names and caption (e.g. a syllabus that runs
    over two pages keeps its course code).
    """
    blocks = []          # finished paragraphs, headings and tables
    paragraph = []       # lines of the paragraph being built
    previous = None      # previous text line on this page
    previous_was_heading = False
    seen_content = False
    last_table = None    # set when the most recent element is a table

    def flush():
        if paragraph:
            blocks.append(_join_lines(paragraph))
            paragraph.clear()

    # A larger-than-body line is a heading only if it is not one line of a
    # multi-line paragraph set in that larger size (some pages use a bigger font).
    text_lines = [item for _, kind, item in elements
                  if kind == "line" and _normalise_for_matching(item["text"]) not in furniture]
    # A run of 3+ tightly spaced lines of one size is a paragraph, never a
    # heading (a heading may wrap onto a second line, but rarely a third).
    in_block = set()
    line_gaps = []       # gaps between lines inside a paragraph, in units of line height
    run = text_lines[:1]
    for a, b in zip(text_lines, text_lines[1:]):
        height = max(a["bottom"] - a["top"], 1.0)
        gap = b["top"] - a["bottom"]
        if (abs(a["size"] - b["size"]) < 0.3 and not a["bold"] and not b["bold"]
                and 0 <= gap < 1.0 * height):
            run.append(b)
            line_gaps.append(gap / height)
        else:
            if len(run) >= 3:
                in_block.update(id(x) for x in run)
            run = [b]
    if len(run) >= 3:
        in_block.update(id(x) for x in run)
    # Normal line spacing on this page. Word documents often use 1.15-1.5 spacing,
    # so a fixed "gap > half a line = new paragraph" rule would split every line.
    usual_gap = statistics.median(line_gaps) if line_gaps else 0.0
    paragraph_gap = max(0.5, 1.5 * usual_gap)

    for _, kind, item in elements:
        if kind == "table":
            flush()
            ncols = len(item[0])
            if ncols == 1:
                title = carried[0] if (not seen_content and carried and carried[2] == 1) else ""
                lines, title = boxed_text_lines(item, title)
                blocks.append("\n".join(lines))
                last_table = (title, None, 1) if title else None
                previous, previous_was_heading = None, False
                seen_content = True
                continue
            caption, header, body = split_table(item)
            if (not seen_content and carried and carried[1] and not caption
                    and ncols == carried[2] > 1):
                caption, header = carried[0], carried[1]
                body = item if item[0] != carried[1] else item[1:]   # drop a repeated header row
            blocks.append("\n".join(rows_to_lines(caption, header, body)))
            last_table = (caption, header, ncols) if header else None
            previous, previous_was_heading = None, False
            seen_content = True
            continue

        if _normalise_for_matching(item["text"]) in furniture:
            continue
        seen_content = True
        last_table = None

        height = max(item["bottom"] - item["top"], 1.0)
        gap = item["top"] - previous["bottom"] if previous else 0.0

        if _is_heading(item, body_size) and id(item) not in in_block:
            flush()
            if previous_was_heading and gap < 0.6 * height:
                blocks[-1] += " " + item["text"]            # heading wrapped onto 2 lines
            else:
                blocks.append("# " + item["text"])
            previous_was_heading = True
        else:
            new_paragraph = gap > paragraph_gap * height or BULLET_START.match(item["text"])
            if paragraph and new_paragraph:
                flush()
            paragraph.append(item["text"])
            previous_was_heading = False
        previous = item

    flush()
    return "\n\n".join(b for b in blocks if b), last_table


# ======================================================================
# The public function
# ======================================================================

def parse_pdf(pdf_path, extract_tables=config.EXTRACT_TABLES):
    """Parse a PDF into {"source", "n_pages", "pages": [{"page", "text", ...}], ...}."""
    pdf_path = Path(pdf_path)

    # Pass 1: read every page into positioned elements
    raw_pages = []
    size_counts = Counter()
    errors = {}
    with pdfplumber.open(pdf_path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            try:
                elements, sizes, n_tables, has_images = _page_elements(page, extract_tables)
            except Exception as e:               # report the page, keep going with the rest
                elements, sizes, n_tables, has_images = [], Counter(), 0, False
                errors[number] = f"could not be read ({type(e).__name__}: {e})"
            size_counts.update(sizes)
            raw_pages.append((number, elements, n_tables, has_images))

    # Pass 2: what the body text looks like, and which lines are headers/footers
    body_size = _body_size(size_counts)
    furniture = _find_page_furniture(
        [[item["text"] for _, kind, item in elements if kind == "line"] for _, elements, _, _ in raw_pages]
    )

    # Pass 3: build clean text for each page
    pages = []
    carried = None
    for number, elements, n_tables, has_images in raw_pages:
        text, carried = _build_page_text(elements, furniture, body_size, carried)
        warning = errors.get(number, "")
        if not warning and len(text) < config.MIN_CHARS_PER_PAGE:
            warning = ("no text layer - probably a scanned image (needs OCR)" if has_images
                       else "almost no text on this page")
        pages.append({"page": number, "text": text, "chars": len(text),
                      "tables": n_tables, "warning": warning})

    return {
        "source": pdf_path.name,
        "n_pages": len(pages),
        "pages": pages,
        "removed_lines": sorted(furniture),
    }
