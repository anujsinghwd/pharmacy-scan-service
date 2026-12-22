from typing import Literal
from pydantic import BaseModel, Field


class OcrWord(BaseModel):
    text: str
    confidence: float = 1.0
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


class ParsedSupplierInfo(BaseModel):
    name: str | None = None
    gstin: str | None = None
    phone: str | None = None
    dlNumbers: list[str] = Field(default_factory=list)


class ParsedBuyerInfo(BaseModel):
    name: str | None = None
    gstin: str | None = None
    phone: str | None = None


class ParsedLineItem(BaseModel):
    srNo: int | None = None
    itemName: str
    pack: str | None = None
    batchNumber: str | None = None
    expiryRaw: str | None = None
    expiryDate: str | None = None
    hsn: str | None = None
    qty: float | None = None
    freeRaw: str | None = None
    freeQty: float = 0.0
    schemeBase: int | None = None
    schemeFree: int | None = None
    mrp: float | None = None
    rate: float | None = None
    effectiveRate: float | None = None
    discountPct: float | None = None
    gstPct: float | None = None
    lineAmount: float | None = None
    expectedAmount: float | None = None
    mathValid: bool | None = None
    confidence: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    sourcePage: int | None = None


class ParsedTotals(BaseModel):
    subtotal: float | None = None
    discountAmount: float | None = None
    taxableAmount: float | None = None
    cgstAmount: float | None = None
    sgstAmount: float | None = None
    igstAmount: float | None = None
    totalTax: float | None = None
    roundOff: float | None = None
    netAmount: float | None = None
    totalQty: float | None = None
    totalProducts: int | None = None
    mathValid: bool | None = None


class ParsedBillDraft(BaseModel):
    billKey: str
    pages: list[int] = Field(default_factory=list)
    printedPageNumbers: list[int] = Field(default_factory=list)
    isDuplicateInUpload: bool = False
    duplicateOfBillKey: str | None = None
    invoiceNumber: str | None = None
    invoiceDate: str | None = None
    invoiceTime: str | None = None
    invoiceType: Literal["CREDIT", "CASH", "UNKNOWN"] = "UNKNOWN"
    supplier: ParsedSupplierInfo = Field(default_factory=ParsedSupplierInfo)
    buyer: ParsedBuyerInfo = Field(default_factory=ParsedBuyerInfo)
    items: list[ParsedLineItem] = Field(default_factory=list)
    totals: ParsedTotals = Field(default_factory=ParsedTotals)
    avgConfidence: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    status: Literal["READY", "NEEDS_REVIEW", "DUPLICATE"] = "NEEDS_REVIEW"


class ScannedPageSummary(BaseModel):
    pageNumber: int
    sourceMode: Literal["DIGITAL_PDF", "OCR"]
    rotationApplied: int = 0
    invoiceNumber: str | None = None
    printedPageNo: int | None = None
    lineCount: int = 0
    avgConfidence: float = 0.0
    durationMs: int = 0
    billKey: str
    warnings: list[str] = Field(default_factory=list)


class ScanBatchResponse(BaseModel):
    fileName: str
    totalPages: int
    uniqueBillsCount: int
    duplicatePagesCount: int
    processingMs: int
    pages: list[ScannedPageSummary] = Field(default_factory=list)
    bills: list[ParsedBillDraft] = Field(default_factory=list)
