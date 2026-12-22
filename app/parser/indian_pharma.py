import calendar
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal

from app.models import (
    OcrWord,
    ParsedBillDraft,
    ParsedBuyerInfo,
    ParsedLineItem,
    ParsedSupplierInfo,
    ParsedTotals,
)


_GSTIN_RE = re.compile(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d])\b", re.IGNORECASE)
_INVOICE_NO_RE = re.compile(
    r"(?:invoice|inv|bill|doc)\s*(?:n[o0]|num|#)\.?\s*[:\-]?\s*([A-Z0-9][A-Z0-9\/\-]{2,24})",
    re.IGNORECASE,
)
_DATE_RE = re.compile(r"\b(\d{1,2})[\/\-\.](\d{1,2})[\/\-\.](\d{2,4})\b")
_TIME_RE = re.compile(r"\b(\d{1,2}:\d{2}\s*(?:AM|PM))\b", re.IGNORECASE)
_PG_NO_RE = re.compile(r"\b(?:pg|page)\s*(?:no\.?|[:\-])\s*(\d{1,3})\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?:\+91[\-\s]?)?([6-9]\d{9})\b")
_DL_RE = re.compile(r"\b([A-Z0-9]{2,6}\d{2}[A-Z]?\d{4,}[A-Z0-9]*)\b")
_SCHEME_RE = re.compile(r"^(\d{1,3})\s*\+\s*(\d{1,3})$")
_EXPIRY_RE = re.compile(r"^(\d{1,2})[\/\-\.](\d{2,4})$")
_EXPIRY_HSN_MERGED_RE = re.compile(r"^(\d{2}[\/\-\.]\d{2})(\d{4,8})$")
_PACK_INLINE_RE = re.compile(r"\b(\d+\s*[\*xX]\s*\d+|\d+\s*['’]?[sS])\b")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "srNo": ("sn", "sno", "srno", "sr", "sl"),
    "itemName": ("itemname", "productname", "item", "product", "description", "particulars", "medicine"),
    "pack": ("pack", "pkg", "packing", "unit"),
    "batch": ("batch", "batchno", "bno", "lot"),
    "exp": ("exp", "expiry", "expdate"),
    "hsn": ("hsn", "hsncode", "sac"),
    "qty": ("qty", "quantity"),
    "free": ("free", "sch", "scheme", "fqty"),
    "mrp": ("mrp",),
    "rate": ("rate", "pts", "ptr", "price"),
    "disc": ("dis", "disc", "discount"),
    "gst": ("gst", "tax"),
    "amount": ("amount", "amt", "value", "total"),
}

_FOOTER_STOP_PHRASES = (
    "total product",
    "total qty",
    "taxable amt",
    "total amount",
    "less discount",
    "add cgst",
    "rounded off",
    "round off",
    "net amount",
    "bank details",
    "terms & conditions",
    "authorised signatory",
    "authorized signatory",
    "all disputes",
)

_DIVIDER_ROW_RE = re.compile(r"[<>]{2,}|^\s*[-=*_]{3,}\s*$")


@dataclass
class VisualLine:
    cy: float
    y1: float
    y2: float
    words: list[OcrWord] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class ParsedPage:
    page_number: int
    invoice_number: str | None
    invoice_date: str | None
    invoice_time: str | None
    invoice_type: Literal["CREDIT", "CASH", "UNKNOWN"]
    printed_page_no: int | None
    supplier: ParsedSupplierInfo
    buyer: ParsedBuyerInfo
    items: list[ParsedLineItem]
    totals: ParsedTotals
    avg_confidence: float
    warnings: list[str]


def _normalize_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _parse_number(raw: str | None) -> float | None:
    if not raw:
        return None
    cleaned = raw.replace("₹", "").replace("Rs.", "").replace("Rs", "").strip()
    match = _NUM_RE.search(cleaned)
    if not match:
        return None
    val_str = match.group(0).replace(",", "")
    try:
        return float(val_str)
    except ValueError:
        return None


def _parse_iso_date(raw: str | None) -> str | None:
    if not raw:
        return None
    match = _DATE_RE.search(raw)
    if not match:
        return None
    day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if year < 100:
        year += 2000
    if not (1 <= month <= 12 and 1 <= day <= 31 and 2000 <= year <= 2100):
        return None
    max_day = calendar.monthrange(year, month)[1]
    if day > max_day:
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def _parse_expiry_to_iso(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip().upper().replace("O", "0").replace(" ", "")
    match = _EXPIRY_RE.match(cleaned)
    if not match:
        return None
    month = int(match.group(1))
    year = int(match.group(2))
    if year < 100:
        year += 2000
    if not (1 <= month <= 12 and 2020 <= year <= 2099):
        return None
    last_day = calendar.monthrange(year, month)[1]
    return f"{year:04d}-{month:02d}-{last_day:02d}"


def _parse_free_or_scheme(raw: str | None) -> tuple[float, int | None, int | None]:
    """
    Distinguish plain free quantity (e.g. '10.0') from Indian pharma scheme notation (e.g. '10+5', '10+3').
    Returns (free_qty, scheme_base, scheme_free).
    """
    if not raw:
        return (0.0, None, None)
    cleaned = raw.strip().replace(" ", "")
    scheme_match = _SCHEME_RE.match(cleaned)
    if scheme_match:
        base = int(scheme_match.group(1))
        free = int(scheme_match.group(2))
        if base > 0 and free >= 0:
            return (0.0, base, free)
    num = _parse_number(cleaned)
    return (max(0.0, num) if num is not None else 0.0, None, None)


def _group_words_into_lines(words: list[OcrWord]) -> list[VisualLine]:
    if not words:
        return []
    heights = sorted(w.height for w in words if w.height > 0)
    median_h = heights[len(heights) // 2] if heights else 14.0
    # Tight enough to separate adjacent table rows even when a photo has slight tilt
    y_tol = max(4.5, median_h * 0.45)

    sorted_words = sorted(words, key=lambda w: (w.cy, w.x1))
    lines: list[VisualLine] = []

    for word in sorted_words:
        best_line: VisualLine | None = None
        best_dist = y_tol + 1.0
        for line in reversed(lines[-6:]):
            dist = abs(word.cy - line.cy)
            if dist <= y_tol and dist < best_dist:
                best_dist = dist
                best_line = line
        if best_line is not None:
            best_line.words.append(word)
            count = len(best_line.words)
            best_line.cy = (best_line.cy * (count - 1) + word.cy) / count
            best_line.y1 = min(best_line.y1, word.y1)
            best_line.y2 = max(best_line.y2, word.y2)
        else:
            lines.append(VisualLine(cy=word.cy, y1=word.y1, y2=word.y2, words=[word]))

    for line in lines:
        line.words.sort(key=lambda w: w.x1)
    lines.sort(key=lambda l: l.cy)
    return lines


def _split_multi_token_header_box(word: OcrWord) -> list[tuple[str, float]]:
    """
    If PaddleOCR merged two adjacent column headers into one box (e.g. 'Mrp Rate'),
    approximate each token's horizontal center proportionally by character position.
    """
    parts = [p for p in word.text.split() if p]
    if len(parts) <= 1:
        return [(word.text, word.cx)]
    total_len = max(1, len(word.text))
    result: list[tuple[str, float]] = []
    cursor = 0
    for part in parts:
        idx = word.text.find(part, cursor)
        if idx < 0:
            idx = cursor
        frac = (idx + len(part) / 2.0) / total_len
        result.append((part, word.x1 + word.width * frac))
        cursor = idx + len(part)
    return result


def _match_column_key(token: str) -> str | None:
    norm = _normalize_token(token)
    if not norm:
        return None
    for col_key, aliases in _COLUMN_ALIASES.items():
        if norm in aliases:
            return col_key
    return None


def _detect_table_header(lines: list[VisualLine]) -> tuple[int | None, dict[str, tuple[float, float]]]:
    """
    Locate the item table header row and compute X-interval bounds for each detected column.
    Returns (line_index, {col_key: (x_min, x_max)}).
    """
    best_idx: int | None = None
    best_cols: dict[str, tuple[float, float, float]] = {}  # (cx, x1, x2)

    for idx, line in enumerate(lines):
        cols_x: dict[str, tuple[float, float, float]] = {}
        for word in line.words:
            whole_key = _match_column_key(word.text)
            if whole_key and whole_key not in cols_x:
                cols_x[whole_key] = (word.cx, word.x1, word.x2)
                continue
            for part, cx in _split_multi_token_header_box(word):
                key = _match_column_key(part)
                if key and key not in cols_x:
                    cols_x[key] = (cx, word.x1, word.x2)

        required_hits = sum(1 for k in ("batch", "exp", "qty", "mrp", "rate", "amount") if k in cols_x)
        if len(cols_x) >= 5 and required_hits >= 3 and len(cols_x) > len(best_cols):
            best_idx = idx
            best_cols = cols_x

    if best_idx is None:
        return (None, {})

    ordered = sorted(best_cols.items(), key=lambda kv: kv[1][0])
    bounds: dict[str, tuple[float, float]] = {}
    for i, (key, (cx, x1, x2)) in enumerate(ordered):
        if i == 0:
            left = 0.0
        else:
            prev_key, (prev_cx, _prev_x1, prev_x2) = ordered[i - 1]
            # Item names are left-aligned right after the narrow Sn/Sr column,
            # so place the boundary just past Sn's right edge instead of the wide midpoint.
            if prev_key == "srNo" and key == "itemName":
                left = prev_x2 + 12.0
            else:
                left = (prev_cx + cx) / 2.0

        if i == len(ordered) - 1:
            right = float("inf")
        else:
            next_key, (next_cx, _next_x1, _next_x2) = ordered[i + 1]
            if key == "srNo" and next_key == "itemName":
                right = x2 + 12.0
            else:
                right = (cx + next_cx) / 2.0

        bounds[key] = (left, right)

    return (best_idx, bounds)


def _assign_word_to_column(word: OcrWord, col_bounds: dict[str, tuple[float, float]]) -> str | None:
    cx = word.cx
    for key, (x_min, x_max) in col_bounds.items():
        if x_min <= cx < x_max:
            return key
    return None


def _extract_header_metadata(
    header_lines: list[VisualLine],
    page_width: float,
) -> tuple[ParsedSupplierInfo, ParsedBuyerInfo, str | None, str | None, str | None, Literal["CREDIT", "CASH", "UNKNOWN"], int | None]:
    supplier = ParsedSupplierInfo()
    buyer = ParsedBuyerInfo()
    invoice_number: str | None = None
    invoice_date: str | None = None
    invoice_time: str | None = None
    invoice_type: Literal["CREDIT", "CASH", "UNKNOWN"] = "UNKNOWN"
    printed_page_no: int | None = None

    mid_x = page_width * 0.48
    supplier_lines: list[str] = []
    buyer_lines: list[str] = []

    for line in header_lines:
        full_text = line.text
        low = full_text.lower()

        if "credit" in low and "invoice" in low:
            invoice_type = "CREDIT"
        elif "cash" in low and "invoice" in low:
            invoice_type = "CASH"

        if invoice_number is None:
            inv_m = _INVOICE_NO_RE.search(full_text)
            if inv_m:
                candidate = inv_m.group(1).strip().strip(":.")
                if candidate.upper() not in ("CREDIT", "CASH", "TAX", "DATE", "TIME", "NO"):
                    invoice_number = candidate

        if invoice_date is None and ("date" in low or _DATE_RE.search(full_text)):
            if "exp" not in low:
                parsed_date = _parse_iso_date(full_text)
                if parsed_date:
                    invoice_date = parsed_date

        if invoice_time is None:
            t_m = _TIME_RE.search(full_text)
            if t_m:
                invoice_time = t_m.group(1).upper().replace("  ", " ")

        if printed_page_no is None:
            pg_m = _PG_NO_RE.search(full_text)
            if pg_m:
                printed_page_no = int(pg_m.group(1))

        # Partition header text left (Supplier) vs right (Buyer)
        left_text = " ".join(w.text for w in line.words if w.cx < mid_x).strip()
        right_text = " ".join(w.text for w in line.words if w.cx >= mid_x).strip()
        if left_text:
            supplier_lines.append(left_text)
        if right_text:
            buyer_lines.append(right_text)

    # Supplier info from left block
    if supplier_lines:
        for sl in supplier_lines:
            low_sl = sl.lower()
            if any(k in low_sl for k in ("tax invoice", "gstin", "lic", "contact", "email", "h.no")):
                continue
            if len(sl) >= 3:
                supplier.name = sl.strip(" .")
                break
        left_blob = "\n".join(supplier_lines)
        gm = _GSTIN_RE.search(left_blob)
        if gm:
            supplier.gstin = gm.group(1).upper()
        pm = _PHONE_RE.search(left_blob)
        if pm:
            supplier.phone = pm.group(1)
        for sl in supplier_lines:
            if "lic" in sl.lower() or "d.l" in sl.lower() or "dl no" in sl.lower():
                found = [tok.strip(",.;") for tok in _DL_RE.findall(sl) if len(tok) >= 8]
                supplier.dlNumbers.extend(found)

    # Buyer info from right block
    if buyer_lines:
        buyer_blob = "\n".join(buyer_lines)
        gm = _GSTIN_RE.search(buyer_blob)
        if gm:
            buyer.gstin = gm.group(1).upper()
        pm = _PHONE_RE.search(buyer_blob)
        if pm:
            buyer.phone = pm.group(1)
        for bl in buyer_lines:
            cleaned = re.sub(r"^\s*to[\.,:;\-\s]+", "", bl, flags=re.IGNORECASE).strip(" .,:;")
            low_bl = cleaned.lower()
            if not cleaned or any(k in low_bl for k in ("tax invoice", "invoice no", "invoiceno", "pg no", "pgno", "date", "time", "sales by", "salesby", "gstin", "d.l", "pan:")):
                continue
            if len(cleaned) >= 3:
                buyer.name = cleaned
                break

    return (supplier, buyer, invoice_number, invoice_date, invoice_time, invoice_type, printed_page_no)


def _extract_totals(footer_lines: list[VisualLine]) -> ParsedTotals:
    totals = ParsedTotals()
    for line in footer_lines:
        txt = line.text
        low = txt.lower()
        compact = re.sub(r"\s+", "", low)

        if "totalproduct" in compact:
            m = re.search(r"totalproduct[:\-]?(\d+)", compact)
            if m:
                totals.totalProducts = int(m.group(1))
        if "totalqty" in compact:
            m = re.search(r"totalqty[:\-]?([\d,]+\.?\d*)", compact)
            if m:
                totals.totalQty = _parse_number(m.group(1))

        if "totalamount" in compact:
            nums = [_parse_number(w.text) for w in line.words]
            vals = [n for n in nums if n is not None]
            if vals:
                totals.subtotal = vals[-1]
        if "lessdiscount" in compact:
            # Right-most value on the line (handles GST summary sharing same Y-line on the left)
            nums = [_parse_number(w.text) for w in line.words]
            vals = [n for n in nums if n is not None]
            if vals:
                totals.discountAmount = abs(vals[-1])
        if "roundedoff" in compact or "roundoff" in compact:
            nums = [_parse_number(w.text) for w in line.words]
            vals = [n for n in nums if n is not None]
            if vals:
                totals.roundOff = vals[-1]
        if "netamount" in compact:
            nums = [_parse_number(w.text) for w in line.words]
            vals = [n for n in nums if n is not None]
            if vals:
                totals.netAmount = vals[-1]
        if "addcgst" in compact:
            nums = [_parse_number(w.text) for w in line.words]
            vals = [n for n in nums if n is not None]
            if vals:
                totals.totalTax = vals[-1]

    # Parse GST% summary row (may share same Y-line as "Less Discount" on the right side)
    for idx, line in enumerate(footer_lines):
        header_compact = re.sub(r"\s+", "", line.text.lower())
        if "taxableamt" in header_compact and idx + 1 < len(footer_lines):
            # Limit to words left of any right-hand summary label (e.g. "Less Discount")
            tax_header_words = [
                w for w in line.words
                if re.sub(r"\s+", "", w.text.lower()) in ("gst%", "taxableamt", "cgstamt", "sgstamt", "igstamt", "totaltax")
            ]
            max_tax_x = (max(w.x2 for w in tax_header_words) + 40.0) if tax_header_words else float("inf")
            row_words = [w for w in footer_lines[idx + 1].words if w.cx <= max_tax_x]
            nums = [n for n in (_parse_number(w.text) for w in row_words) if n is not None]
            if len(nums) >= 6:
                totals.taxableAmount = nums[1]
                totals.cgstAmount = nums[2]
                totals.sgstAmount = nums[3]
                totals.igstAmount = nums[4]
                totals.totalTax = nums[5]
            elif len(nums) == 5:
                totals.taxableAmount = nums[0]
                totals.cgstAmount = nums[1]
                totals.sgstAmount = nums[2]
                totals.igstAmount = nums[3]
                totals.totalTax = nums[4]
            break

    # Cross-check totals math
    if totals.subtotal is not None and totals.netAmount is not None:
        disc = totals.discountAmount or 0.0
        tax = totals.totalTax or 0.0
        rnd = totals.roundOff or 0.0
        expected_net = round(totals.subtotal - disc + tax + rnd, 2)
        totals.mathValid = abs(expected_net - totals.netAmount) <= 1.0

    return totals


def _validate_line_math(item: ParsedLineItem) -> None:
    if item.qty is None or item.rate is None or item.lineAmount is None:
        item.mathValid = None
        return

    if item.schemeBase and item.schemeFree is not None and (item.schemeBase + item.schemeFree) > 0:
        factor = item.schemeBase / float(item.schemeBase + item.schemeFree)
        item.effectiveRate = round(item.rate * factor, 2)
        expected = round(item.qty * item.rate * factor, 2)
    else:
        item.effectiveRate = item.rate
        expected = round(item.qty * item.rate, 2)

    item.expectedAmount = expected
    tol = max(0.75, abs(expected) * 0.015)
    if abs(item.lineAmount - expected) <= tol:
        item.mathValid = True
    else:
        item.mathValid = False
        item.warnings.append(
            f"Line math mismatch: expected {expected:.2f}, printed {item.lineAmount:.2f}"
        )


def _is_footer_line(line: VisualLine) -> bool:
    compact = re.sub(r"\s+", "", line.text.lower())
    return any(re.sub(r"\s+", "", phrase) in compact for phrase in _FOOTER_STOP_PHRASES)


def _is_divider_row(text: str) -> bool:
    if _DIVIDER_ROW_RE.search(text):
        return True
    low = text.lower()
    if "nrx items" in low or "schedule h" in low or "cold chain" in low:
        return True
    return False


def parse_page_words(page_number: int, words: list[OcrWord]) -> ParsedPage:
    warnings: list[str] = []
    if not words:
        return ParsedPage(
            page_number=page_number,
            invoice_number=None,
            invoice_date=None,
            invoice_time=None,
            invoice_type="UNKNOWN",
            printed_page_no=None,
            supplier=ParsedSupplierInfo(),
            buyer=ParsedBuyerInfo(),
            items=[],
            totals=ParsedTotals(),
            avg_confidence=0.0,
            warnings=["No readable text detected on page"],
        )

    page_width = max(w.x2 for w in words)
    avg_conf = round(sum(w.confidence for w in words) / max(1, len(words)), 4)
    lines = _group_words_into_lines(words)

    header_idx, col_bounds = _detect_table_header(lines)
    if header_idx is None:
        header_lines = lines[: min(12, len(lines))]
        footer_lines = lines[min(12, len(lines)) :]
        supplier, buyer, inv_no, inv_date, inv_time, inv_type, pg_no = _extract_header_metadata(
            header_lines, page_width
        )
        totals = _extract_totals(footer_lines)
        warnings.append("Could not detect item table header row")
        return ParsedPage(
            page_number=page_number,
            invoice_number=inv_no,
            invoice_date=inv_date,
            invoice_time=inv_time,
            invoice_type=inv_type,
            printed_page_no=pg_no,
            supplier=supplier,
            buyer=buyer,
            items=[],
            totals=totals,
            avg_confidence=avg_conf,
            warnings=warnings,
        )

    header_lines = lines[:header_idx]
    supplier, buyer, inv_no, inv_date, inv_time, inv_type, pg_no = _extract_header_metadata(
        header_lines, page_width
    )

    body_lines: list[VisualLine] = []
    footer_lines: list[VisualLine] = []
    in_footer = False
    for line in lines[header_idx + 1 :]:
        if not in_footer and _is_footer_line(line):
            in_footer = True
        if in_footer:
            footer_lines.append(line)
        else:
            body_lines.append(line)

    items: list[ParsedLineItem] = []
    for line in body_lines:
        raw_line_text = line.text.strip()
        if not raw_line_text or _is_divider_row(raw_line_text):
            continue

        cells: dict[str, list[OcrWord]] = defaultdict(list)
        for word in line.words:
            col = _assign_word_to_column(word, col_bounds)
            if col:
                cells[col].append(word)

        def cell_text(key: str) -> str | None:
            ws = cells.get(key)
            if not ws:
                return None
            return " ".join(w.text for w in ws).strip() or None

        item_name = cell_text("itemName")
        batch_raw = cell_text("batch")
        exp_raw = cell_text("exp")
        qty_raw = cell_text("qty")
        mrp_raw = cell_text("mrp")
        rate_raw = cell_text("rate")
        amt_raw = cell_text("amount")

        # Require an item row to look like an actual medicine entry (skip stray text / dividers)
        has_numeric_anchor = any(_parse_number(v) is not None for v in (qty_raw, mrp_raw, rate_raw, amt_raw))
        if not item_name or not has_numeric_anchor:
            continue

        pack = cell_text("pack")
        if not pack:
            inline_pack = _PACK_INLINE_RE.search(item_name)
            if inline_pack:
                pack = inline_pack.group(1).replace(" ", "")

        sr_num_val = _parse_number(cell_text("srNo"))
        sr_no = int(sr_num_val) if sr_num_val is not None and sr_num_val > 0 else None

        batch_clean = re.sub(r"\s+", "", batch_raw).upper() if batch_raw else None
        hsn_raw = cell_text("hsn")
        # Handle OCR merging adjacent Exp + HSN boxes (e.g. "03/283004", "09/27300490")
        if exp_raw:
            compact_exp = re.sub(r"\s+", "", exp_raw).upper().replace("O", "0")
            merged_m = _EXPIRY_HSN_MERGED_RE.match(compact_exp)
            if merged_m:
                exp_raw = merged_m.group(1)
                if not hsn_raw:
                    hsn_raw = merged_m.group(2)
        exp_iso = _parse_expiry_to_iso(exp_raw)
        qty_val = _parse_number(qty_raw)
        free_raw = cell_text("free")
        free_qty, scheme_base, scheme_free = _parse_free_or_scheme(free_raw)
        mrp_val = _parse_number(mrp_raw)
        rate_val = _parse_number(rate_raw)
        disc_val = _parse_number(cell_text("disc"))
        gst_val = _parse_number(cell_text("gst"))
        amt_val = _parse_number(amt_raw)
        hsn_clean = re.sub(r"\D", "", hsn_raw or "") or None

        item_conf = round(
            sum(w.confidence for w in line.words) / max(1, len(line.words)),
            4,
        )

        item_warnings: list[str] = []
        if not batch_clean:
            item_warnings.append("Missing batch number")
        if exp_raw and not exp_iso:
            item_warnings.append(f"Unrecognized expiry format: {exp_raw}")
        if mrp_val is not None and rate_val is not None and rate_val > mrp_val:
            item_warnings.append("Purchase rate exceeds MRP")

        item = ParsedLineItem(
            srNo=sr_no,
            itemName=item_name,
            pack=pack,
            batchNumber=batch_clean,
            expiryRaw=exp_raw,
            expiryDate=exp_iso,
            hsn=hsn_clean,
            qty=qty_val,
            freeRaw=free_raw,
            freeQty=free_qty,
            schemeBase=scheme_base,
            schemeFree=scheme_free,
            mrp=mrp_val,
            rate=rate_val,
            discountPct=disc_val,
            gstPct=gst_val,
            lineAmount=amt_val,
            confidence=item_conf,
            warnings=item_warnings,
            sourcePage=page_number,
        )
        _validate_line_math(item)
        items.append(item)

    totals = _extract_totals(footer_lines)
    if totals.subtotal is not None and items and all(i.lineAmount is not None for i in items):
        sum_lines = round(sum(i.lineAmount or 0.0 for i in items), 2)
        if abs(sum_lines - totals.subtotal) > 1.0:
            warnings.append(f"Line items sum ({sum_lines:.2f}) != Subtotal ({totals.subtotal:.2f})")

    if not inv_no:
        warnings.append("Could not detect Invoice No.")
    if not inv_date:
        warnings.append("Could not detect Invoice Date")

    return ParsedPage(
        page_number=page_number,
        invoice_number=inv_no,
        invoice_date=inv_date,
        invoice_time=inv_time,
        invoice_type=inv_type,
        printed_page_no=pg_no,
        supplier=supplier,
        buyer=buyer,
        items=items,
        totals=totals,
        avg_confidence=avg_conf,
        warnings=warnings,
    )


def _normalize_invoice_key(inv_no: str) -> str:
    """Normalize common OCR O/0 confusion inside invoice numbers for duplicate detection (e.g. TO00782 -> T000782)."""
    upper = re.sub(r"[^A-Z0-9]", "", inv_no.upper())
    return re.sub(r"(?<=[A-Z0-9])O(?=\d)|(?<=\d)O(?=[A-Z0-9])", "0", upper)


def _normalize_bill_identity(page: ParsedPage) -> tuple[str, str]:
    supplier_id = (
        page.supplier.gstin
        or _normalize_token(page.supplier.name or "")
        or "unknown-supplier"
    ).upper()
    inv_no = (
        _normalize_invoice_key(page.invoice_number)
        if page.invoice_number
        else f"PAGE-{page.page_number}"
    )
    return (supplier_id, inv_no)


def group_pages_into_bills(parsed_pages: list[ParsedPage]) -> tuple[list[ParsedBillDraft], dict[int, str]]:
    """
    Combine multi-page invoices (same invoice # + different printed PG No.) and
    detect duplicate photos/pages inside the same PDF (same invoice # + same printed PG No.).
    """
    bills: list[ParsedBillDraft] = []
    page_to_bill_key: dict[int, str] = {}
    canonical_by_identity: dict[tuple[str, str], ParsedBillDraft] = {}

    for page in parsed_pages:
        identity = _normalize_bill_identity(page)
        base_key = f"{identity[0]}::{identity[1]}"

        if page.invoice_number and identity in canonical_by_identity:
            existing = canonical_by_identity[identity]
            printed_pg = page.printed_page_no
            is_duplicate_page = (
                printed_pg is not None and printed_pg in existing.printedPageNumbers
            ) or (printed_pg is None and len(existing.pages) >= 1 and bool(page.items) and len(page.items) == len(existing.items) and all(
                a.itemName == b.itemName and a.batchNumber == b.batchNumber and a.qty == b.qty
                for a, b in zip(page.items, existing.items)
            ))

            if is_duplicate_page:
                dup_key = f"{base_key}::DUP-{page.page_number}"
                dup_draft = ParsedBillDraft(
                    billKey=dup_key,
                    pages=[page.page_number],
                    printedPageNumbers=[printed_pg] if printed_pg is not None else [],
                    isDuplicateInUpload=True,
                    duplicateOfBillKey=existing.billKey,
                    invoiceNumber=page.invoice_number,
                    invoiceDate=page.invoice_date,
                    invoiceTime=page.invoice_time,
                    invoiceType=page.invoice_type,
                    supplier=page.supplier,
                    buyer=page.buyer,
                    items=page.items,
                    totals=page.totals,
                    avgConfidence=page.avg_confidence,
                    warnings=[
                        f"Duplicate of bill {existing.invoiceNumber} (page {existing.pages[0]}) in this upload"
                    ],
                    status="DUPLICATE",
                )
                bills.append(dup_draft)
                page_to_bill_key[page.page_number] = dup_key
                continue

            # Merge continuation page (e.g., PG No.2 of same invoice)
            existing.pages.append(page.page_number)
            if printed_pg is not None:
                existing.printedPageNumbers.append(printed_pg)
            existing.items.extend(page.items)
            if page.totals.netAmount is not None:
                existing.totals = page.totals
            existing.warnings.extend(page.warnings)
            existing.avgConfidence = round(
                (existing.avgConfidence + page.avg_confidence) / 2.0, 4
            )
            page_to_bill_key[page.page_number] = existing.billKey
            continue

        draft = ParsedBillDraft(
            billKey=base_key,
            pages=[page.page_number],
            printedPageNumbers=[page.printed_page_no] if page.printed_page_no is not None else [],
            invoiceNumber=page.invoice_number,
            invoiceDate=page.invoice_date,
            invoiceTime=page.invoice_time,
            invoiceType=page.invoice_type,
            supplier=page.supplier,
            buyer=page.buyer,
            items=list(page.items),
            totals=page.totals,
            avgConfidence=page.avg_confidence,
            warnings=list(page.warnings),
            status="NEEDS_REVIEW",
        )
        bills.append(draft)
        page_to_bill_key[page.page_number] = draft.billKey
        if page.invoice_number:
            canonical_by_identity[identity] = draft

    # Assign final status for each non-duplicate draft
    for draft in bills:
        if draft.isDuplicateInUpload:
            draft.status = "DUPLICATE"
            continue
        has_header = bool(draft.invoiceNumber and draft.invoiceDate)
        has_items = len(draft.items) > 0
        all_items_valid = has_items and all(
            (i.mathValid is not False) and bool(i.batchNumber) and bool(i.expiryDate)
            for i in draft.items
        )
        totals_ok = draft.totals.mathValid is not False
        if has_header and all_items_valid and totals_ok and not draft.warnings:
            draft.status = "READY"
        else:
            draft.status = "NEEDS_REVIEW"

    return bills, page_to_bill_key
