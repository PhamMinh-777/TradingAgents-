# Báo cáo tiến độ nghiên cứu khoa học sinh viên

**Ngày đối chiếu 15/12/2026** · Phạm vi kiểm tra 2020–2025 · Test 2026 vẫn khóa

**Đề tài** — Ứng dụng mô hình ngôn ngữ lớn (LLM) và hệ thống đa tác tử (Multi-agents) hỗ trợ ra quyết định tham khảo trong phân tích tài chính và giao dịch chứng khoán.

## 1. Kết quả chính

Nhóm đã xây dựng bộ dữ liệu nghiên cứu gồm bảy bảng cho hai giai đoạn, triển khai kiểm soát thời điểm thông tin khả dụng, chạy các mô-đun định lượng trên dữ liệu huấn luyện và thử nghiệm trích xuất thông tin bằng LLM cục bộ. Phần cần chứng minh tiếp theo là chất lượng của hệ thống đa tác tử khi phối hợp các nguồn dữ liệu trên tập kiểm định. Chưa có bằng chứng đủ để kết luận hệ thống cải thiện dự báo.

## 2. Cơ sở khoa học và thiết kế

Nhóm tổng hợp chín tài liệu trong mục 8 của [BM02](../materials/BM/BM02.docx). Tám nghiên cứu có PDF cục bộ. Với Khanh và cộng sự, nhóm đối chiếu [tóm tắt tại thư viện VKU](https://elib.vku.udn.vn/handle/123456789/7585). Trong phạm vi tài liệu đã xem xét, câu hỏi còn mở là liệu các tác tử có bổ sung thông tin cho nhau khi cùng phân tích văn bản tiếng Việt, cùng chịu giới hạn về thời gian công bố và cùng được kiểm tra nguy cơ ghi nhớ kiến thức lịch sử.

Theo [DEC-001 và DEC-003](../DECISIONS.md), mẫu gồm VCB, BID, CTG, MBB, ACB, TCB và VPB. VNINDEX là chỉ số đối chiếu. Thiết kế dự báo ba lớp UP, DOWN và SIDEWAYS sử dụng chân trời năm phiên. Ngưỡng ±1,5% vẫn là ứng viên vì [cấu hình](../configs/research.yaml) ghi tau_verified là false. Kết quả của bảy ngân hàng không đại diện cho toàn thị trường.

Căn cứ gồm [tổng quan tài liệu](01_literature_review.md) và [đặc tả dữ liệu](01_universe_and_data_schema.md).

## 3. Bộ dữ liệu đã xây dựng

Đối chiếu trực tiếp 14 tệp Parquet với [manifest](../data/processed/phase02_manifest.json). Cả 14 tệp khớp số dòng và SHA-256. Cột thời gian khả dụng của từng bảng không có giá trị trống và nằm đúng giai đoạn. Mã băm chỉ xác nhận tính toàn vẹn so với manifest. Độ chính xác của nguồn cần được kiểm tra riêng.

| Bảng | Huấn luyện 2020–2024 | Kiểm định 2025 | Tổng |
|---|---:|---:|---:|
| Giá và khối lượng cổ phiếu | 8.515 | 1.743 | 10.258 |
| VNINDEX | 1.250 | 249 | 1.499 |
| Lịch phiên | 1.250 | 249 | 1.499 |
| Khoản mục tài chính | 25.912 | 5.740 | 31.652 |
| Công bố thông tin HOSE | 3.372 | 780 | 4.152 |
| Sự kiện doanh nghiệp | 1.531 | 291 | 1.822 |
| Tin tức | 2.851 | 111 | 2.962 |

Mỗi bảng có đơn vị quan sát riêng. Một báo cáo tài chính chứa nhiều khoản mục. Một sự kiện có thể bắt nguồn từ một công bố. Vì vậy không cộng các bảng thành số mẫu độc lập. Dữ liệu cổ phiếu bao phủ từ 02/01/2020 đến 31/12/2025. ACB có 1.264 dòng, sáu mã còn lại có 1.499 dòng mỗi mã. Kiểm tra trên cả hai tập không thấy trùng khóa mã–ngày hoặc trùng article_id.

[Xem bảng đối chiếu từng tệp, thời gian đầu–cuối, nguồn và SHA-256](doi_chieu_du_lieu_2026-12-15.csv). Dùng các thư mục train và validation. Các tệp mẫu ở cấp trên và outputs/tables/data_quality.csv cũ không phản ánh đầy đủ bộ dữ liệu này.

## 4. Kiểm soát rò rỉ và xác minh kỹ thuật

Nhóm phân biệt ngày kết thúc kỳ kế toán với thời điểm báo cáo có thể được sử dụng. [Bộ kiểm tra thời gian](../src/utils/assert_no_future.py) so sánh đến thời điểm cụ thể, giúp chặn cả trường hợp tin đăng sau giờ quyết định trong cùng ngày. Trong bảng tài chính, 23.616 dòng mang nhãn verified do pipeline gán, 7.544 dòng dùng độ trễ 45 ngày và 492 dòng dùng độ trễ 90 ngày. Chưa kiểm chứng thủ công toàn bộ các nhãn này.

Khi chạy lại trực tiếp trên Train đến hết ngày 31/12/2024, nhóm ghi nhận các kết quả kỹ thuật sau.

| Mô-đun | Bằng chứng thực thi | Giới hạn diễn giải |
|---|---|---|
| [Đặc trưng định lượng](../src/features/pipeline.py) | 8.515 dòng đầu ra, 8.375 dòng đủ trường và 316 dòng tỷ số ngân hàng | Chưa chứng minh khả năng dự báo |
| [Trạng thái thị trường](../src/regime/causal.py) | Detector.fit chạy thành công trên VNINDEX Train | Chưa đánh giá độ ổn định ở Validation |
| [Nghiên cứu sự kiện](../src/eventstudy/market.py) | 3.039 công bố đủ điều kiện tạo 33.429 dòng theo phiên. Loại 297 trường hợp thiếu cửa sổ và 36 trường hợp thiếu lợi suất | Chưa chứng minh tác động nhân quả hoặc ý nghĩa thống kê |

Nghiên cứu sự kiện dùng bảng 3.372 công bố Train, không dùng bảng 1.531 sự kiện làm mẫu số. Mỗi công bố đủ điều kiện có 11 phiên từ −5 đến +5. Cửa sổ ước lượng từ −120 đến −21 nằm trước cửa sổ sự kiện.

## 5. Thử nghiệm LLM và tích hợp

Nhóm sử dụng Ollama với Qwen2.5 3B, nhiệt độ 0, lưu cache SHA-256 và kiểm tra đầu ra bằng [Pydantic](../src/llm/schemas.py). [Bảng kết quả thử nghiệm](../outputs/tables/phase03/candidate_titles_cf8a1deffdc6b12a.parquet) gồm ba tiêu đề HOSE. Cả ba phản hồi hợp lệ về cấu trúc. Hai trong ba loại sự kiện khớp đánh giá thủ công. Thông báo VPB lấy ý kiến cổ đông bị phân loại other thay cho governance dù mô hình tự đánh giá độ tin cậy 1,0. Đây là bằng chứng cụ thể cho thấy cần kiểm tra nội dung ngoài việc kiểm tra JSON. Mẫu quá nhỏ để ước lượng độ chính xác chung. [Báo cáo thử nghiệm](03_feature_and_extraction_report.md) ghi nhận 954 token, không phát sinh phí API.

[Module tích hợp](../src/agents/phase05.py) tiếp nhận báo cáo chuyên gia có dấu thời gian, kết hợp trạng thái thị trường, bối cảnh sự kiện và kiểm tra rủi ro. Lần chạy lại bộ kiểm thử ngoại tuyến trên bản sao tách biệt của mã nguồn đạt **70/70 trong 8,18 giây**. Kết quả này xác nhận hành vi trong các ca kiểm thử. [Trình chạy kiểm định](../scripts/validate_phase05.py) vẫn thiếu votes.parquet, risk.parquet và calendar.parquet trong validation. Bảng sessions hiện có chưa phải lịch quyết định theo hợp đồng đầu vào đó.

## 6. Hạn chế và công việc tiếp theo

1. Tất cả 10.258 dòng giá đều có adjustment_basis là unverified_raw và adj_close trống. Cần xác minh cách nhà cung cấp xử lý sự kiện doanh nghiệp.
2. Cả 2.962 bản ghi tin tức đều gắn nguồn CafeF. Không có bài trong tháng 09/2024 và 11/2025. Cần phân biệt tháng thực sự không có tin với lỗi thu thập.
3. Không có bản ghi công bố nào chứa danh sách mã băm tệp đính kèm khác rỗng. Chưa thể tuyên bố đã kiểm chứng toàn bộ PDF gốc.
4. DEC-008 ghi vnstock 5.1.0 trong khi môi trường kiểm tra hiện tại dùng 6.0.4. Cần xác định môi trường đã tạo dữ liệu. Commit gần nhất là c2511b2, nhiều thay đổi đang nằm trong workspace.
5. Cần hoàn thiện báo cáo tác tử, mở rộng kiểm tra LLM trên văn bản đầy đủ và chạy tích hợp trên Validation. Chưa công bố Accuracy, F1 hoặc hiệu quả đầu tư của hệ thống. Không sử dụng Test trong lần đối chiếu này.

## 7. Đoạn trình bày ngắn trước giảng viên

“Đến thời điểm báo cáo, nhóm em đã xây dựng bảy bảng dữ liệu cho bảy ngân hàng HOSE, tách riêng huấn luyện và kiểm định theo thời gian. Nhóm đã đối chiếu đủ 14 tệp với hồ sơ dữ liệu và chạy lại các mô-đun đặc trưng, trạng thái thị trường và nghiên cứu sự kiện trên tập huấn luyện. Điểm nhóm chú trọng là chỉ sử dụng thông tin đã có tại thời điểm phân tích. Khi thử LLM trên ba tiêu đề thật, nhóm phát hiện một trường hợp mô hình trả đúng định dạng nhưng hiểu sai loại sự kiện. Vì vậy, bước tiếp theo là kiểm chứng nguồn và nội dung, sau đó đánh giá toàn bộ hệ thống đa tác tử trên dữ liệu kiểm định năm 2025.”
