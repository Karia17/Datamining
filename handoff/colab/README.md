# Chạy model cuối trên Google Colab

Bộ bàn giao có hai file:

| File | Nội dung |
|---|---|
| [FINAL_MODEL_Colab.ipynb](../../notebooks/FINAL_MODEL_Colab.ipynb) | Notebook chứa code hiện hành và các bước chạy |
| [final_model_inputs.zip](final_model_inputs.zip) | Khoảng 50,54 MiB: train/test, bốn cache và config/bằng chứng cần thiết |

## Cách dùng

1. Mở Google Colab → File → Upload notebook → chọn `FINAL_MODEL_Colab.ipynb`.
2. Dùng CPU, chọn Run all. Notebook cài Python 3.12.10 và requirements vào môi trường riêng; cần Internet cho bước setup.
3. Khi được hỏi, upload `final_model_inputs.zip`. Hoặc điền đường dẫn ZIP trên Drive vào `INPUT_ZIP_ON_DRIVE` ở bước 3.
4. Nhận `submission.csv` và `co3029_final_outputs.zip` qua các cell download.

Để chạy lại evaluation, bật `RUN_REPLAY=True` ở bước 6. Mặc định chỉ verify và refit toàn train. Seed chính là 20261111; có thể chọn 20261113 để replay seed phụ.

## Những phần được mang theo

Notebook nhúng code của `run_model.py`, `model/`, công cụ verify/export cần thiết, năm module gốc và requirements. Source được nén, giữ nguyên bytes/CRLF để hash gốc vẫn hợp lệ. Có thể mở code tại thanh Files trong Colab sau giải nén.

Sau đợt đơn giản hóa code, `model/workflows.py` chỉ điều phối predict/replay; kiểm chứng nằm ở `scripts/validation/workflow_checks.py` và được nhúng kèm notebook. ZIP đầu vào giữ nguyên. Để cập nhật code nhúng sau chỉnh sửa, chạy `python scripts/preparation/build_final_model_colab.py --refresh-source`, rồi kiểm tra bằng công cụ bên dưới.

ZIP đầu vào chứa đúng các file cần cho verify/predict/replay. Hai CSV, cache ZIP/NPY, config và bằng chứng được sao nguyên từ repo; không tạo cache mới. Gói không chứa API key, `.secrets/`, môi trường ảo, toàn bộ lịch sử thử nghiệm hoặc bộ test integration.

Model chỉ dùng title-only, học nhãn train và dùng lại fold/rule đã lưu. Không tìm tham số, thu thập abstract hoặc nộp Kaggle. Public 0.67610 do người dùng báo bằng ảnh.

## Kiểm chứng và giới hạn

Kiểm tra local gói bằng:

```powershell
.\.venv\Scripts\python.exe scripts/validation/check_final_model_colab.py --replay
```

Công cụ giải nén vào thư mục tạm, kiểm tra từng file khớp nguồn, gọi thật CLI verify/predict/replay và giả lập giao diện upload/download của Colab. Không ghi đè artifact gốc.

Ngày 17/11/2026, người dùng chạy Colab/Linux và cung cấp kết quả refit: đúng 596 ID/thứ tự, 336 priority dương, 27 giá trị lệch tối đa khoảng 1e-11 so với bản Windows, không đổi chọn/bỏ. Thứ tự xếp hạng chưa được xác nhận từ output đó.

Notebook hiện gọi predict với `--allow-numerical-match`: chỉ chấp nhận sai số tuyệt đối <=1e-10 (rtol=0), đúng ID/thứ tự, finite/không âm, giữ nguyên chọn/bỏ và toàn bộ thứ tự đọc (priority giảm, ID chuỗi tăng khi hòa điểm). `verification.json` vẫn ghi hash thực tế và `matches_selected_submission=false` nếu khác bytes; kết quả tương đương số ghi `verification_mode=numerical_equivalence`. Không thay bản CSV hoặc hash chốt. CLI predict mặc định và replay vẫn yêu cầu khớp bytes. Bản notebook cập nhật chưa được người dùng xác nhận lại trên Colab.

Notebook dùng [uv environments](https://docs.astral.sh/uv/pip/environments/) để tách môi trường vì [runtime Colab có thể thay đổi](https://research.google.com/colaboratory/runtime-version-faq.html).
