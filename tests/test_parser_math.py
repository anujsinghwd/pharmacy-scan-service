import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.models import OcrWord
from app.parser.indian_pharma import group_pages_into_bills, parse_page_words


def _w(text: str, x1: float, y1: float, x2: float | None = None, y2: float | None = None) -> OcrWord:
    width = x2 if x2 is not None else x1 + max(20.0, len(text) * 7.5)
    bottom = y2 if y2 is not None else y1 + 14.0
    return OcrWord(text=text, confidence=0.97, x1=x1, y1=y1, x2=width, y2=bottom)


def _header_row(y: float = 180.0) -> list[OcrWord]:
    return [
        _w("Sn", 10, y, 30),
        _w("Item Name", 40, y, 220),
        _w("Pack", 230, y, 280),
        _w("Batch", 290, y, 370),
        _w("Exp", 380, y, 425),
        _w("HSN", 435, y, 485),
        _w("Qty", 495, y, 540),
        _w("Free", 550, y, 600),
        _w("Mrp", 610, y, 665),
        _w("Rate", 675, y, 735),
        _w("Dis%", 745, y, 790),
        _w("GST%", 800, y, 845),
        _w("Amount", 855, y, 935),
    ]


class TestIndianPharmaParser(unittest.TestCase):
    def test_revansh_page1_plain_and_scheme_math(self) -> None:
        words = [
            _w("REVANSH MEDICALS", 10, 20, 260),
            _w("To. RAJ MEDICAL STORE.", 520, 20, 820),
            _w("GSTIN:09ABLFR5955M1Z9", 10, 70, 250),
            _w("TAX INVOICE-CREDIT", 280, 95, 490),
            _w("Invoice No.: T000784", 520, 95, 720),
            _w("PG No.1", 800, 95, 900),
            _w("Date : 27-10-2026", 520, 118, 720),
            _w("Time : 07:05 PM", 740, 118, 910),
            *_header_row(180),
            _w("1.", 10, 215, 28),
            _w("TRU-URO-150", 40, 215, 190),
            _w("1*10", 230, 215, 275),
            _w("TT-260888", 290, 215, 365),
            _w("03/28", 380, 215, 422),
            _w("3004", 435, 215, 480),
            _w("20.0", 495, 215, 535),
            _w("10.0", 550, 215, 595),
            _w("215.00", 610, 215, 662),
            _w("163.83", 675, 215, 730),
            _w("5.00", 745, 215, 788),
            _w("5.0", 800, 215, 840),
            _w("3276.60", 855, 215, 930),
            _w("2.", 10, 240, 28),
            _w("LEVINXT ING.5ML", 40, 240, 200),
            _w("VAIL", 230, 240, 275),
            _w("2502", 290, 240, 355),
            _w("09/27", 380, 240, 422),
            _w("300490", 435, 240, 482),
            _w("25.0", 495, 240, 535),
            _w("10+3", 550, 240, 595),
            _w("122.89", 610, 240, 662),
            _w("93.63", 675, 240, 730),
            _w("5.00", 745, 240, 788),
            _w("5.0", 800, 240, 840),
            _w("1800.58", 855, 240, 930),
            _w("Total Product :2", 10, 500, 160),
            _w("Total Qty: 45.0", 220, 500, 360),
            _w("TOTAL AMOUNT", 520, 530, 700),
            _w("5,077.18", 830, 530, 930),
            _w("Less Discount", 520, 552, 700),
            _w("253.86", 830, 552, 930),
            _w("Add CGST+SGST", 520, 574, 700),
            _w("241.16", 830, 574, 930),
            _w("ROUNDED OFF(+/-)", 520, 596, 700),
            _w("-0.48", 830, 596, 930),
            _w("NET AMOUNT", 520, 620, 700),
            _w("5,064.00", 830, 620, 930),
        ]
        page = parse_page_words(1, words)
        self.assertEqual(page.invoice_number, "T000784")
        self.assertEqual(page.invoice_date, "2026-10-27")
        self.assertEqual(page.invoice_type, "CREDIT")
        self.assertEqual(page.supplier.gstin, "09ABLFR5955M1Z9")
        self.assertEqual(page.printed_page_no, 1)
        self.assertEqual(len(page.items), 2)

        first, second = page.items
        self.assertEqual(first.batchNumber, "TT-260888")
        self.assertEqual(first.expiryDate, "2028-03-31")
        self.assertEqual(first.freeQty, 10.0)
        self.assertTrue(first.mathValid)

        self.assertEqual(second.batchNumber, "2502")
        self.assertEqual(second.schemeBase, 10)
        self.assertEqual(second.schemeFree, 3)
        self.assertTrue(second.mathValid)

        self.assertEqual(page.totals.netAmount, 5064.0)
        self.assertTrue(page.totals.mathValid)

    def test_duplicate_page_divider_and_inline_pack(self) -> None:
        p2_words = [
            _w("REVANSH MEDICALS", 10, 20, 260),
            _w("GSTIN:09ABLFR5955M1Z9", 10, 70, 250),
            _w("TAX INVOICE-CASH", 280, 95, 490),
            _w("Invoice No.: T000782", 520, 95, 720),
            _w("PG No.1", 800, 95, 900),
            _w("Date : 26-10-2026", 520, 118, 720),
            *_header_row(180),
            _w(">>>>>NRX ITEMS<<<<<", 40, 202, 220),
            _w("1.", 10, 225, 28),
            _w("NOVALEPT CHRONO 500 TAB 1*10", 40, 225, 220),
            _w("9AT255", 290, 225, 365),
            _w("03/29", 380, 225, 422),
            _w("300490", 435, 225, 482),
            _w("10.0", 495, 225, 535),
            _w("10+5", 550, 225, 595),
            _w("99.75", 610, 225, 662),
            _w("76.00", 675, 225, 730),
            _w("5.00", 745, 225, 788),
            _w("5.0", 800, 225, 840),
            _w("506.67", 855, 225, 930),
        ]
        page2 = parse_page_words(2, p2_words)
        page3_dup = parse_page_words(3, p2_words)

        self.assertEqual(len(page2.items), 1)
        self.assertEqual(page2.items[0].pack, "1*10")
        self.assertTrue(page2.items[0].mathValid)

        bills, _ = group_pages_into_bills([page2, page3_dup])
        self.assertEqual(len(bills), 2)
        self.assertEqual(bills[0].status, "READY")
        self.assertEqual(bills[1].status, "DUPLICATE")
        self.assertTrue(bills[1].isDuplicateInUpload)


if __name__ == "__main__":
    unittest.main()
