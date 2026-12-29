# Cấu trúc dự án

Thư mục gốc giữ mã nghiên cứu theo BM02. Bản tham khảo từ [vn-banking-llm-agents tại a13aa03](https://github.com/NamDucDoan121106/vn-banking-llm-agents/tree/a13aa03138a7ab2c9fd2687506e6a8a77a4ef9d5) nằm trong `vn_banking_agents/`. Mỗi bộ có `src/`, `config/`, `tests/` và môi trường phụ thuộc riêng. Chạy kiểm thử từ đúng thư mục gốc của từng bộ để tránh nhập nhầm module.

Web, bot, tiện ích trình duyệt và các thử nghiệm của kho nguồn chỉ được lưu để đối chiếu. Dự án BM02 không tự khởi chạy các thành phần này. Một số kiểm thử của bản tham khảo cần dữ liệu thực của kho nguồn. Không trỏ chúng vào dữ liệu BM02.

## Lịch sử đổi tên thư mục kiểm chứng

Từ lần đồng bộ ngày 29/12/2026, kho nguồn chỉ còn thư mục Stage 3. Bản gộp giữ tên `03_disclosure_register/` và cập nhật các đường dẫn tương ứng. Có thể tra cứu cả năm thư mục trong `5b95b32:vn_banking_agents/` trước khi gộp.

| Tên mới | Tên gốc | Mục đích |
|---|---|---|
| 02_disclosure_evidence | NCKH_DISCLOSURE_VERIFICATION_STAGE2 | Kiểm chứng bằng chứng công bố |
| 03_disclosure_register | NCKH_DISCLOSURE_VERIFICATION_STAGE3 | Đối chiếu sổ công bố |
| 04_financial_statements | NCKH_FUNDAMENTAL_VERIFICATION_STAGE4 | Kiểm chứng báo cáo tài chính |
| 04a_source_reconciliation | NCKH_STAGE4A_P1 | Đối chiếu nguồn số liệu |
| 05_point_in_time | NCKH_PIT_VERIFICATION_STAGE5 | Kiểm tra thời điểm thông tin khả dụng |

Các script cấp cao giữ nguyên vị trí tương đối vì có phụ thuộc đường dẫn. Dữ liệu, CSV, kết quả chạy và cấu hình IDE của kho nguồn được loại khỏi bản làm việc. Một số script cần tệp đầu vào riêng. Lịch sử Git nguồn vẫn chứa các tệp này. Các kết quả và quyết định mô hình trong tài liệu nguồn chưa được phê duyệt cho BM02.
