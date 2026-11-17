# Tài liệu đồ án Khai phá dữ liệu CO3029

Bắt đầu ở đây. Các file `01`–`05` là tài liệu hiện hành, đặt tên tiếng Việt không dấu theo thứ tự đọc. Cập nhật ngày 17/11/2026.

## Đọc file nào?

| Thứ tự | Tài liệu | Dùng để làm gì? |
|---|---|---|
| 1 | [Tổng quan dự án](01_TONG_QUAN_DU_AN.md) | Nắm bài toán, model đã chốt và các thư mục |
| 2 | [Hướng dẫn đọc code](02_HUONG_DAN_DOC_CODE.md) | Hiểu dữ liệu, các nhánh model và cách tạo priority |
| 3 | [Hướng dẫn chạy](03_HUONG_DAN_CHAY.md) | Cài môi trường, kiểm tra và tái lập kết quả |
| 4 | [Báo cáo model](04_BAO_CAO_MODEL.md) | Lấy phương pháp, tham số, kết quả và nguồn để viết report |
| 5 | [Bàn giao nhóm](05_BAN_GIAO_NHOM.md) | Biết phần đã có, việc còn thiếu và file giao cho từng vai trò |

Muốn chạy model: mở file `03`. Đang đọc `model/pipeline.py`: mở file `02`. Người ghép báo cáo đọc file `04` và `05`.

## Tài liệu bổ sung

| Vị trí | Nội dung |
|---|---|
| [Chạy model trên Colab](../handoff/colab/README.md) | Một notebook kèm ZIP dữ liệu/cache, chạy verify/refit/replay và tải CSV |
| [Tạo cache SPECTER2](colab/HUONG_DAN_TAO_CACHE.md) | Quy trình Colab khi thiếu cache; hiện không cần chạy lại |
| [Knowledge_Base.pdf](Knowledge_Base.pdf) | Tài liệu nguồn của môn học, giữ nguyên bản |
| [Kho tài liệu lịch sử](archive/README.md) | Tài liệu trước khi chốt, thử nghiệm và mapping đường dẫn cũ |

## Trạng thái chung

Model đã chốt ngày 13/11/2026 để làm báo cáo. Public **0.67610** do người dùng cung cấp bằng ảnh; chưa đối chiếu bytes trên Kaggle. Các điểm CV là kết quả phát triển đã được xem nhiều lần. Không tiếp tục tối ưu hoặc tạo cache mới trong lần chỉnh tài liệu này.

Nguồn cấu hình là [config/final_model.json](../config/final_model.json). Số liệu và giới hạn tập trung trong file `04`; lệnh chạy tập trung trong file `03`.
