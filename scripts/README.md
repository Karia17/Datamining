# Mã nguồn hỗ trợ và thí nghiệm

- `preparation/`: chuẩn bị metadata, đóng gói notebook và tạo cache. Sau khi chốt model, chỉ cần khi thiếu artifact hoặc nghiên cứu cách chuẩn bị.
- `experiments/`: các phương án đã khảo sát. Một số runner có output/history paths cũ; xem run tương ứng và mapping trước khi dùng.
- `analysis/`: audit, tổng hợp kết quả và export ở các giai đoạn trước. Các exporter lịch sử có thể nhắm tới đường dẫn cũ hoặc output đã hoàn tất.

Điểm chạy chuẩn cho model cuối là [run_model.py](../run_model.py) với lệnh `verify`, `predict`, `replay`, `report-assets`, `test`. CLI thiết lập import paths cần thiết. Năm module lõi vẫn ở gốc để bảo toàn nguồn đã khóa.

Không chạy tất cả script theo thứ tự. Đọc [PROJECT_MAP.md](../doc/PROJECT_MAP.md) và [REPRODUCE.md](../doc/REPRODUCE.md) trước. Toàn bộ kết quả cũ được giữ trong `runs/` và `results/`.
