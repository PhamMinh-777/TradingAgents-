# Cấu trúc dự án

Thư mục gốc giữ mã nghiên cứu theo BM02. Bộ mã từ [vn-banking-llm-agents](https://github.com/NamDucDoan121106/vn-banking-llm-agents/tree/01ac50a9a584a1c42961faeead2e2c80143e9f0b) nằm trong `vn_banking_agents/`. Mỗi bộ có `src/`, `config/`, `tests/` và môi trường phụ thuộc riêng. Chạy kiểm thử từ đúng thư mục gốc của từng bộ để tránh nhập nhầm module.

## Các thư mục kiểm chứng trong vn_banking_agents

| Tên mới | Tên gốc | Mục đích |
|---|---|---|
| 02_disclosure_evidence | NCKH_DISCLOSURE_VERIFICATION_STAGE2 | Kiểm chứng bằng chứng công bố |
| 03_disclosure_register | NCKH_DISCLOSURE_VERIFICATION_STAGE3 | Đối chiếu sổ công bố |
| 04_financial_statements | NCKH_FUNDAMENTAL_VERIFICATION_STAGE4 | Kiểm chứng báo cáo tài chính |
| 04a_source_reconciliation | NCKH_STAGE4A_P1 | Đối chiếu nguồn số liệu |
| 05_point_in_time | NCKH_PIT_VERIFICATION_STAGE5 | Kiểm tra thời điểm thông tin khả dụng |

Các script cấp cao giữ nguyên vị trí tương đối vì có phụ thuộc đường dẫn. Dữ liệu, CSV, kết quả chạy và cấu hình IDE của kho nguồn được loại khỏi bản làm việc. Một số script cần tệp đầu vào riêng. Lịch sử Git nguồn vẫn chứa các tệp này. Các kết quả và quyết định mô hình trong tài liệu nguồn chưa được phê duyệt cho BM02.
