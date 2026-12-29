# Tích hợp có chọn lọc từ vn-banking-llm-agents

Ngày 24/12/2026, dự án ghép các chức năng phù hợp từ [bản 546e462 của Nam](https://github.com/NamDucDoan121106/vn-banking-llm-agents/tree/546e462ca6e9521d52c22e2b5153373ab851ee3c) vào mã gốc tại `310bafb`. Bản lưu `vn_banking_agents/` khi đó ở mốc `01ac50a`. Ngày 29/12/2026, bản lưu được [đồng bộ riêng lên a13aa03](../PROJECT_LAYOUT.md). Mã gốc giữ nguyên các chức năng bên dưới. Không cần thêm đường dẫn của bản lưu vào `PYTHONPATH`.

Bản lưu sau đó được hợp nhất vào thư mục gốc. Xem [cấu trúc hiện hành](../PROJECT_LAYOUT.md).

## Phạm vi

| Nguồn bên Nam | Mã tích hợp | Quyết định |
|---|---|---|
| `src/features/news_extractor.py` | `src/llm/extraction_batch.py`, `scripts/extract_phase03.py` | Xử lý theo lô, lưu tiến độ từng yêu cầu và thử lại khi đứt kết nối. Mỗi tin có ngữ cảnh riêng. |
| `src/data/events.py` | `src/data/events.py` | Nhận diện “bán ưu đãi” có ngữ cảnh cổ phiếu hoặc cổ phần. |
| `src/reporting/bm02_alignment.py` | `src/reporting/classification.py` | Tính Accuracy và F1 bằng ma trận nhầm lẫn. Giữ DEC-003 và ba lớp trong cấu hình. |
| `src/reporting/llm_audit.py` | `src/reporting/validation.py`, `src/agents/orchestrator.py` | Dùng trạng thái kiểm chứng theo vai trò và token ghi nhận từ Ollama. |
| `src/experiments/agent_ablation.py` | `compare_validation` | So sánh từng cặp kết quả cùng mã và thời điểm. Không tạo biến thể hay thay đổi trọng số. |

Dự án giữ nguyên các quyết định về nhãn, mô hình, prompt, dữ liệu v2 và tập test. Các cấu hình đối chứng, ablation, chi phí giao dịch và mở test vẫn cần phê duyệt theo `DEC-005`, `DEC-009` và `DEC-010`. M6, M7, bot, web, dữ liệu và báo cáo của kho nguồn nằm ngoài lần tích hợp này.

## Kiểm tra trên máy

Chạy từ thư mục gốc với môi trường Python của dự án. Lệnh sau chỉ ước tính phần việc chưa có trong cache.

```powershell
.\.venv\Scripts\python.exe -m scripts.extract_phase03 data/processed/validation/news.parquet --as-of 2025-12-31T23:59:59+07:00 --limit 3 --workers 2
```

Khi thực thi cục bộ bằng `--execute`, số yêu cầu đồng thời mặc định là 1, tối đa 4. Ollama có thể xếp hàng tùy tài nguyên máy. Chưa đo tốc độ thực tế. Nếu mất kết nối hoặc hết thời gian chờ, hệ thống thử lại một lần theo thứ tự. Khi bị gián đoạn, chạy lại cùng lệnh để dùng các phản hồi đã lưu. Mỗi phản hồi được ghi qua tệp tạm và đổi tên trong cùng thư mục. JSON sai hoặc thiếu bằng chứng giữ nguyên trạng thái lỗi. Dữ liệu chỉ có tiêu đề dùng để kiểm tra riêng.

## Chấm lại quyết định đã lưu

```powershell
.\.venv\Scripts\python.exe -m scripts.audit_phase04 --as-of 2025-12-31T23:59:59+07:00
```

Lệnh đọc `outputs/tables/phase04/decisions.jsonl`, kiểm tra số dòng và SHA-256 của hai bảng validation theo `data/processed/dataset_release_v2.json`, rồi tính lại nhãn từ giá và lịch phiên. Thời điểm chấm phải nằm trong validation và bao phủ mọi quyết định trong tệp. Kết quả in ra màn hình. Tệp đầu vào không bị ghi đè. Việc kiểm tra này xác nhận nhãn theo dữ liệu hiện có, không xác nhận phiên bản prompt đã sinh nhật ký cũ.

Khi chạy Phase 04, `audit_summary.json` và `audit_summary.csv` nhận thêm các trường sau.

- `classification` chứa Accuracy, F1 macro, F1 có trọng số, F1 từng lớp, số mẫu và ma trận với hàng là nhãn thật, cột là dự đoán. Lớp không có cả mẫu thật lẫn dự đoán nhận F1 bằng 0 nếu tập chấm có mẫu. Khi chưa có nhãn nào đủ thời gian quan sát, chỉ số là `null`.
- `unresolved` đếm các quyết định chưa có kết quả hợp lệ. Các quyết định này vẫn tham gia kiểm toán LLM. Quyết định dự phòng có nhãn thật vẫn được chấm.
- `audit_by_role` và `fallback_count` dùng trạng thái từ bộ kiểm tra schema và trích dẫn. Sai schema không đủ để kết luận mô hình bịa thông tin.
- `uncached_usage` chỉ tính lần gọi mới. Tổng token cũ vẫn bao gồm phản hồi cache. Với nhật ký cũ trộn hai loại lượt gọi mà thiếu chi tiết, chi phí tài nguyên chưa biết được biểu diễn bằng `null`.
- `compare_validation(reference, variant, outcomes, as_of=...)` nhận hai danh sách quyết định và cùng một bảng nhãn từ `targets`. Hàm từ chối trùng mã/phiên hoặc lệch tập quan sát, trả chênh lệch theo chiều biến thể trừ tham chiếu, kể cả giá trị âm.
