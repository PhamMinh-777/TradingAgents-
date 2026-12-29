# Cấu trúc và vận hành dự án NCKH

Mã tại `fec8ad9` và [bản nguồn a13aa03 của Nam](https://github.com/NamDucDoan121106/vn-banking-llm-agents/tree/a13aa03138a7ab2c9fd2687506e6a8a77a4ef9d5) đã được gộp tại thư mục gốc. Chạy mọi lệnh bên dưới từ đây. Tài liệu trong `docs/upstream/` ghi lại phiên bản nguồn và kết quả do tác giả báo cáo. Những hướng dẫn cài đặt cũ không áp dụng cho web hợp nhất.

## Cài và chạy

Dùng Docker Desktop với Linux containers. Nếu chính sách PowerShell hạn chế script, chạy trực tiếp lệnh Compose.

```powershell
docker compose --env-file config/compose.env up --build -d --wait
docker compose --env-file config/compose.env logs --tail 30 web
docker compose --env-file config/compose.env down
```

Ba lệnh lần lượt khởi chạy, xem log và dừng dịch vụ. Mở http://127.0.0.1:8501 sau khi dịch vụ báo healthy. Với bộ wheel Linux x86-64 cho Python 3.13 trong `.cache/web-wheels/`, dùng `.\scripts\run_advisor_web.ps1 -Docker` để chọn thêm `compose.offline.yaml`. Chế độ này cần đủ wheel phụ thuộc và image nền Python. Để tải bộ wheel lên máy Windows x86-64 đã có Python 3.13, dùng lệnh sau trước khi chạy script Docker.

```powershell
.\.venv\Scripts\python.exe -m pip download --only-binary=:all: --platform manylinux_2_28_x86_64 --platform manylinux_2_27_x86_64 --platform manylinux_2_24_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 --platform manylinux1_x86_64 --dest .cache/web-wheels -r requirements-web.txt
```

Nếu chạy bằng Python, tạo môi trường một lần trên máy mới rồi cài các phụ thuộc. Chỉ cần `requirements-web.txt` nếu chỉ chạy giao diện.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.web.server --no-auto-sync
```

## Dữ liệu và giới hạn

- Web đọc `data/processed/dataset_release_v2.json` cùng các bảng `ohlcv_long`, `vnindex`, `fundamentals`, `news`, `corporate_events` và `disclosures` dạng Parquet trong cả `train/` và `validation/`. Tab kiểm định cần thêm `validation/sessions.parquet`. Giữ nguyên tệp của cùng một bản phát hành, vì ứng dụng kiểm tra SHA-256 và số dòng.
- Chọn nhật ký `outputs/tables/phase04/decisions.jsonl` hoặc `outputs/tables/phase04_backup_YYYYMMDD_HHMMSS/decisions.jsonl`. Chấm lại không ghi tệp. Chạy lại CLI Phase 04 có thể thay thế nhật ký hiện tại, vì vậy sao lưu trước.
- Docker gắn dữ liệu và bảng kết quả ở chế độ chỉ đọc. Không đưa kho dữ liệu, cache hoặc thông tin đăng nhập vào image. Thư mục test không được gắn vào container. Máy mới cần bản sao dữ liệu hợp lệ từ nhóm nghiên cứu.
- `src/web/research.py` ghép VN-Index với giá theo phiên, lọc tin tức, sự kiện và báo cáo theo thời điểm khả dụng. Bảng cân đối chỉ dùng báo cáo quý hợp nhất theo VND. Mục thiếu chỉ tiêu không được tự điền. Chưa có dữ liệu chuẩn hóa cho ROE, NIM và tăng trưởng lợi nhuận trong bản chuyển đổi này.
- `src/agents/orchestrator.py` điều phối Phase 04. `council.py`, `council_schemas.py`, `self_learning_bot.py` và `debate_veto.py` hỗ trợ mô phỏng M6 và M7. Web không huấn luyện lại mô hình, không nạp bộ nhớ M6 hay trọng số từ kho nguồn. Đây là mô phỏng lịch sử theo quy tắc, chưa tái lập kết quả thử nghiệm của Nam.
- Chat và bản tin dùng quy tắc theo mặc định. Khi chọn LLM, máy chủ dùng Ollama với model trong `configs/research.yaml`. Trong Docker, kết nối qua `host.docker.internal:11434`. Ứng dụng không yêu cầu khóa API để khởi động.
- Các chương trình thử nghiệm riêng trong `src/experiments/`, trình thu thập và báo cáo cũ có thể cần thêm tệp nguồn hoặc kết quả trung gian. Chúng không chạy lúc mở web. Đồng bộ trực tuyến bị tắt trong chế độ dùng bản phát hành đã khóa.

## Bảo trì

Cấu hình mặc định của CLI và web là `configs/research.yaml`. Giữ `config/config.yaml` cho chương trình cũ truyền đường dẫn tường minh. Dùng `.\.venv\Scripts\python.exe -m pytest tests -q` để kiểm tra chung. Một số kiểm thử tích hợp cần dữ liệu trên máy. Không nạp hay chạy tập test 2026 khi chưa được duyệt.
