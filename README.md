# MedDesk Purchase Bill Scan Service (FastAPI + PaddleOCR)

Self-hosted, **100% free / open-source** OCR & Indian pharmacy invoice parsing daemon consumed by `backend/` (`POST /purchases/scan`). No Docker required.

## Features
- **Fast digital PDF path:** Uses PyMuPDF (`fitz`) to extract exact word coordinates directly when a PDF has embedded text (instant, zero OCR).
- **Scanned PDF & phone photo path:** OpenCV perspective flatten + CLAHE contrast normalization + automatic `0° / 90° / 180° / 270°` rotation fix + **PaddleOCR**.
- **Indian distributor invoice parser:**
  - Dynamic column-header detection (`Sn`, `Item Name`, `Pack`, `Batch`, `Exp`, `HSN`, `Qty`, `Free`, `Mrp`, `Rate`, `Dis%`, `GST%`, `Amount`).
  - Handles plain free qty (`10.0`) **and** scheme notation (`10+5`, `10+3` with effective rate math `qty × rate × X / (X + Y)`).
  - Skips divider rows (e.g. `>>>>>NRX ITEMS<<<<<`) and extracts inline pack sizes (`1*10`) when the `Pack` column is blank.
  - Cross-checks line item math and invoice totals (`TOTAL AMOUNT − Discount + Tax + Round Off = NET AMOUNT`).
- **Multi-bill PDF handling:**
  - Splits separate invoices bundled in one PDF by `Invoice No.`.
  - Merges continuation pages with the same `Invoice No.` and different `PG No.`.
  - Flags duplicate pages with the same `Invoice No.` and same `PG No.` automatically.

## Python Setup (No Docker)

> **Recommended Python:** `3.10`, `3.11`, or `3.12` (PaddlePaddle CPU wheels may not yet exist for Python 3.14+).

```bash
cd /Users/anujsingh/Documents/pharmacy/scan-service
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
chmod +x start.sh
```

## Running as a Daemon

### Option A — PM2 (matches `backend/ecosystem.config.cjs`)
```bash
pm2 start ecosystem.config.cjs
pm2 save
pm2 logs pharmacy-scan-service
```

### Option B — Direct `uvicorn` / `start.sh`
```bash
./start.sh
```

### Option C — `systemd` (Linux server)
```ini
[Unit]
Description=MedDesk Scan Service (FastAPI + PaddleOCR)
After=network.target

[Service]
Type=simple
WorkingDirectory=/path/to/pharmacy/scan-service
ExecStart=/path/to/pharmacy/scan-service/start.sh
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

## Backend Connection

Set in `backend/.env`:
```env
SCAN_SERVICE_URL=http://127.0.0.1:8100
SCAN_SERVICE_API_KEY=your-shared-secret   # optional; must match INTERNAL_API_KEY
SCAN_SERVICE_TIMEOUT_MS=120000
```

Endpoints exposed by the FastAPI daemon:
- `GET /health`
- `POST /v1/scan/purchase-bills` (`multipart/form-data` with field `file`)

## Notes on OCR Engine
- **Default (`OCR_ENGINE=rapidocr`):** Runs the exact same **PaddleOCR PP-OCRv4** models via **ONNX Runtime**. Recommended on **macOS Apple Silicon (ARM64)** and Linux CPU — initializes in ~0.1s, avoids `paddlepaddle 2.6.2` ARM64 CPU deadlocks, and uses much less RAM.
- **Optional (`OCR_ENGINE=paddleocr`):** Native PaddlePaddle backend for Linux x86_64/GPU servers (uncomment `paddlepaddle` / `paddleocr` in `requirements.txt`).

## Run Parser Math Tests

```bash
python3 -m unittest discover -s tests -v
```
