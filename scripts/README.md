# Mã nguồn hỗ trợ và thí nghiệm

- `preparation/`: chuẩn bị metadata, đóng gói notebook và tạo cache. Sau khi chốt model, chỉ cần khi thiếu artifact hoặc nghiên cứu cách chuẩn bị.
- `experiments/`: các phương án đã khảo sát. Một số runner có output/history paths cũ; xem run tương ứng và mapping trước khi dùng.
- `validation/`: audit baseline/regression, kiểm chứng artifact và export. `project_support.py` cung cấp verify/report-assets cho CLI; `export_kaggle_candidate.audit_run` tính lại metric từ OOF. Hàm `run()` của exporter phục vụ giai đoạn lịch sử, có thể ghi output đã hoàn tất.
- `history/`: `report_kaggle_067.py`, `summarize_continuation.py`, `summarize_specter_runs.py` tổng hợp các giai đoạn thử nghiệm trước, không thuộc pipeline fit/predict/replay hiện hành.

Điểm chạy chuẩn cho model cuối là [run_model.py](../run_model.py) với lệnh `verify`, `predict`, `replay`, `report-assets`, `test`. CLI thiết lập import paths cần thiết. Năm module lõi vẫn ở gốc để bảo toàn nguồn đã khóa.

Không chạy tất cả script theo thứ tự. Đọc [01_TONG_QUAN_DU_AN.md](../doc/01_TONG_QUAN_DU_AN.md) và [03_HUONG_DAN_CHAY.md](../doc/03_HUONG_DAN_CHAY.md) trước. Toàn bộ kết quả cũ được giữ trong `runs/` và `results/`.

Các script được di chuyển vẫn hiểu đường dẫn dữ liệu tương đối từ **gốc repo**; imports hỗ trợ cả package và chạy trực tiếp bằng đường dẫn file. Khi refactor, chỉ kiểm tra compile/import, không chạy các hàm audit/export/tổng hợp lịch sử vì chúng có thể ghi `runs/`, CSV hoặc cache cũ.

`model/evaluation.py` chứa metric Q/R/S; `history/rule_selection.py` giữ phép chọn rule trong inner CV lịch sử. `validation/workflow_checks.py` kiểm chứng CSV và ghi bằng chứng cho predict/replay. Người phụ trách metric cần kiểm tra cả metric và `validation/`. Công việc EDA, itemset/clustering và error analysis có khu vực riêng tại [analysis/](../analysis/).
