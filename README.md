# vn-llm-agents — Multi-Agent LLM Financial Analysis & Reference Decision Support

Official research repository for the Student Scientific Research Project (*Nghiên cứu Khoa học Sinh viên — NCKHSV*, Academic Year 2026–2027, Ton Duc Thang University):

> **Đề tài (`BM02.docx`)**: *"Ứng dụng mô hình ngôn ngữ lớn (LLM) và hệ thống đa tác tử (Multi-agents) hỗ trợ ra quyết định tham khảo trong phân tích tài chính và giao dịch chứng khoán."*

---

## Chạy ứng dụng hợp nhất

Mở PowerShell ở thư mục gốc. Chọn **một** lệnh để chạy web trên cổng 8501.

```powershell
# Docker Desktop
.\scripts\run_advisor_web.ps1 -Docker -OpenBrowser

# Hoặc dùng môi trường Python hiện có
.\scripts\run_advisor_web.ps1 -OpenBrowser
```

Mở [giao diện nghiên cứu](http://127.0.0.1:8501). Tab **Kiểm định mô hình** chấm lại từng nhật ký Phase 04. Chọn bản lưu để xem lần chạy trước. Các thẻ điểm luôn tính trên toàn bộ nhật ký đã chọn. Bộ lọc mã chỉ thay đổi bảng chi tiết. Tab **Mô phỏng M6 / M7** hiển thị kết quả theo quy tắc tại phiên cuối của validation. Hai tab dùng chung bộ dữ liệu, nhưng không dùng chung kết quả dự đoán.

Web cần các bảng train và validation của bản phát hành v2 trên máy. Dữ liệu không nằm trong bản checkout hiện tại. Lịch sử Git nguồn vẫn có các tệp cũ. Xem [cấu trúc, cách cài và giới hạn](PROJECT_LAYOUT.md). Chạy `docker compose --env-file config/compose.env down` để dừng Docker hoặc nhấn Ctrl+C trong terminal Python.

## 1. Project Scope & Invariant Research Principles

Strictly governed by `materials/BM/BM02.docx` (Form `TT/P.QLPTKHCN/13/BM02`):

- **Stock Universe**: 5–10 equities listed on **HOSE** within a comparable industry group (proposed 7 commercial banks: `VCB, BID, CTG, MBB, ACB, TCB, VPB` + `VNINDEX` benchmark; see `DECISIONS.md` `DEC-001`).
- **Historical Data Window**: Daily granularity across **`2020-01-01` to `2026-09-30`** (`[01/2020 – 09/2026]`), integrating daily OHLCV, quarterly/annual financial statements, corporate disclosures (*công bố thông tin*), and Vietnamese financial news (*tin tức*).
- **Chronological Data Splits (Zero Shuffling)**:
  - **Train / Calibration**: `2020-01-01` – `2024-12-31`
  - **Validation**: `2025-01-01` – `2025-12-31`
  - **Test (Held-Out)**: `2026-01-01` – `2026-09-30` (locked until Phase 06 out-of-sample evaluation)
- **Prediction Framing**: **Reference-only** 3-class stock trend classification (**`UP` / `DOWN` / `SIDEWAYS`** — *tăng / giảm / đi ngang*), evaluated strictly via **historical backtesting** (`Accuracy`, `F1-score`, `Return`, `Sharpe Ratio`), baseline comparisons, and component ablation studies.
- **Leakage Prevention**: Enforced via `src.utils.assert_no_future.assert_no_future`, statutory/actual publication lags (`available_date` for financial statements, `published_at` for news/disclosures), causal market-regime filtering, and LLM knowledge-cutoff / memorization audits.

---

See the [selective integration guide](docs/04_selective_integration.md) for checkpointed extraction, validation metrics and offline replay of saved Phase 04 decisions.

## 2. Repository Structure

```text
NCKH/
├── AGENTS.md               # Mandatory governance & anti-leakage rules for AI agents
├── PROJECT_BRIEF.md        # Authoritative summary of BM02 objectives, scope, timeline & budget
├── RESEARCH_PLAN.md        # Detailed implementation plan & acceptance criteria (Phases 00–08)
├── PROGRESS.md             # Phase checklist & live execution status
├── DECISIONS.md            # Research decisions, uncertainties & human approval queue
├── CHANGELOG.md            # Auditable project change history
├── configs/
│   └── research.yaml       # Authoritative research parameters & BM02 constraints
├── config/
│   └── config.yaml         # Legacy-compatible runtime configuration
├── docs/                   # Phase deliverables (literature review, schemas, audit reports)
├── scripts/                # Reproducible CLI entrypoints per research phase
├── prompts/                # Versioned system prompts & structured extraction templates
├── src/
│   ├── data/               # Ingestion & standardization (prices, fundamentals, events, news, disclosures)
│   ├── features/           # Point-in-time quantitative & structured sentiment features
│   ├── llm/                # Unified LLM client (Ollama/API), SHA-256 disk cache & Pydantic schemas
│   ├── agents/             # Technical, Fundamental, News/Disclosure & Coordinator agents
│   ├── regime/             # Causal Market Regime Detection module
│   ├── eventstudy/         # Corporate disclosure Event Study module
│   ├── backtest/           # Point-in-time HOSE backtesting engine & risk management
│   ├── experiments/        # Baseline runners, ablation matrix & leakage probes
│   ├── reporting/          # Automated generation of thesis tables & figures
│   └── utils/              # Config loader, paths, deterministic seeding, logging & assert_no_future
├── tests/                  # Offline unit & leakage-guard test suite (pytest)
├── notebooks/              # Reproducible setup & Google Colab GPU notebooks (00_setup.ipynb)
├── data/                   # raw/, interim/, processed/ datasets (gitignored)
├── outputs/                # tables/, figures/, logs/, reports/, artifacts/ (gitignored)
├── materials/              # Authoritative BM02.docx proposal & reference literature PDFs
├── requirements.txt        # Python dependencies (including vnstocks package index)
└── .env.example            # Template for environment variables & API keys (never commit .env)
```

---

## 3. Environment Setup & Verification

### 3.1 Local Windows Setup (PowerShell)

1. **Create and activate the isolated virtual environment (`.venv`)**:
   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies** (`requirements.txt` automatically includes `--extra-index-url https://vnstocks.com/api/packages` for `vnstock>=5.0.0`):
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
3. **Configure environment variables**:
   ```powershell
   Copy-Item .env.example .env
   # Edit .env with your VNSTOCK_API_KEY and optional LLM API keys (never commit .env)
   ```
4. **Verify environment & run unit tests**:
   ```powershell
   python -m src.utils.check_env
   pytest tests/ -v
   ```

### 3.2 Google Colab Setup (GPU T4)

Open and execute `notebooks/00_setup.ipynb` on a T4 GPU runtime to configure Colab Secrets, install dependencies, and run local open-weight Ollama inference (`qwen2.5:3b`) at zero API cost.

---

## 4. Governance & Phase Execution Workflow

1. Review `AGENTS.md` and `PROJECT_BRIEF.md` before making any changes.
2. Consult `RESEARCH_PLAN.md` for phase acceptance criteria and `DECISIONS.md` for items requiring human PI / Faculty Advisor approval.
3. Update `PROGRESS.md` and `CHANGELOG.md` at every phase gate before advancing.

> **Disclaimer**: This repository is developed strictly for academic research under TDTU's Student Scientific Research program. All model predictions are historical/reference-only analytical outputs and do not constitute financial or investment advice.
