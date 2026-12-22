import secrets
import time
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.models import ScanBatchResponse, ScannedPageSummary
from app.ocr_engine import ocr_engine
from app.parser.indian_pharma import group_pages_into_bills, parse_page_words
from app.pdf_loader import extract_document_pages

ALLOWED_MIME_TYPES = {
    "application/pdf",
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/tiff",
}

settings = get_settings()

app = FastAPI(
    title="MedDesk Purchase Bill Scan Service",
    version="1.0.0",
    description="Self-hosted FastAPI + PaddleOCR service for parsing Indian pharmacy supplier invoices.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Internal-Api-Key"],
)


def verify_internal_key(x_internal_api_key: str | None = Header(default=None)) -> None:
    expected = settings.internal_api_key.strip()
    if not expected:
        return
    if not x_internal_api_key or not secrets.compare_digest(x_internal_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid internal API key")


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "pharmacy-scan-service",
        "engine": ocr_engine.backend_name,
        "ocrInitialized": ocr_engine.is_initialized(),
        "ocrInitError": ocr_engine.init_error,
        "maxFileSizeMb": settings.max_file_size_mb,
        "maxPages": settings.max_pages,
        "pdfRenderDpi": settings.pdf_render_dpi,
    }


@app.post(
    "/v1/scan/purchase-bills",
    response_model=ScanBatchResponse,
    dependencies=[Depends(verify_internal_key)],
)
async def scan_purchase_bills(file: UploadFile = File(...)) -> ScanBatchResponse:
    filename = file.filename or "upload.pdf"
    content_type = (file.content_type or "").lower()

    if content_type and content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{content_type}'. Allowed: PDF, JPG, PNG, WEBP, BMP, TIFF.",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(file_bytes) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds max size of {settings.max_file_size_mb} MB",
        )

    t0 = time.perf_counter()
    try:
        loaded_pages = await run_in_threadpool(
            extract_document_pages, file_bytes, content_type, filename
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read or OCR document: {exc}",
        ) from exc

    parsed_pages = []
    page_timings: dict[int, int] = {}
    for lp in loaded_pages:
        pt0 = time.perf_counter()
        parsed = parse_page_words(lp.page_number, lp.words)
        page_timings[lp.page_number] = int((time.perf_counter() - pt0) * 1000)
        parsed_pages.append(parsed)

    bills, page_to_bill_key = group_pages_into_bills(parsed_pages)

    page_summaries: list[ScannedPageSummary] = []
    for lp, parsed in zip(loaded_pages, parsed_pages):
        page_summaries.append(
            ScannedPageSummary(
                pageNumber=lp.page_number,
                sourceMode=lp.source_mode,
                rotationApplied=lp.rotation_applied,
                invoiceNumber=parsed.invoice_number,
                printedPageNo=parsed.printed_page_no,
                lineCount=len(parsed.items),
                avgConfidence=parsed.avg_confidence,
                durationMs=page_timings.get(lp.page_number, 0),
                billKey=page_to_bill_key[lp.page_number],
                warnings=parsed.warnings,
            )
        )

    duplicate_pages = sum(1 for b in bills if b.isDuplicateInUpload)
    unique_bills = len(bills) - duplicate_pages
    total_ms = int((time.perf_counter() - t0) * 1000)

    return ScanBatchResponse(
        fileName=filename,
        totalPages=len(loaded_pages),
        uniqueBillsCount=unique_bills,
        duplicatePagesCount=duplicate_pages,
        processingMs=total_ms,
        pages=page_summaries,
        bills=bills,
    )
