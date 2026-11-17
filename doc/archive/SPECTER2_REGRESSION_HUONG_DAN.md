# Đợt Colab thứ hai — SPECTER2 regression adapter

> Đã hoàn tất đợt tạo cache này. Model đã chốt Public 0.67610; xem [tái lập model cuối](../REPRODUCE.md). Notebook hiện ở `notebooks/SPECTER2_Regression_Colab.ipynb`, ZIP upload ở `colab_inputs/specter2_regression_input.zip`. Output lịch sử bên dưới đã tồn tại; dùng tên mới trong `runs/` nếu tái lập. Chạy lệnh local từ thư mục gốc project.

Đợt đầu dùng proximity adapter đã có cải thiện nhỏ, chưa đạt mục tiêu S > 0.66600.
Hai thử nghiệm CPU thêm (joint kernel và author kernel) chưa vượt quy trình vòng đầu.
Đợt này giữ nguyên văn bản, dữ liệu và quy tắc encode; chỉ thay adapter để kiểm chứng tác động.

AllenAI mô tả `specter2_regression` dành cho embedding đầu vào các mô hình regression như SVR:
https://huggingface.co/allenai/specter2_regression . Đây là giả thuyết cần đo trên dữ liệu này,
không phải bằng chứng chắc chắn tăng điểm.

1. Upload **SPECTER2_Regression_Colab.ipynb** lên Colab.
2. Chọn T4 GPU, Run all, mount cùng Google Drive.
3. Upload **specter2_regression_input.zip** khi notebook yêu cầu.
4. Chép **specter2_regression_cache.zip** vào `cache/specter2_regression_cache.zip` trong project.

Không ghi đè `specter2_cache.zip` cũ. Checkpoint trên Drive dùng fingerprint của model lock,
nên hai adapter không trộn cache. Môi trường dùng bản sửa virtualenv đã chạy được ở đợt trước.
Không cần lấy thêm abstract trong Colab; vẫn dùng 1.604 abstract đã xác minh của đợt đầu.

Sau khi cache về:

```powershell
.\.venv\Scripts\python.exe evaluate_specter2.py --cache-zip cache/specter2_regression_cache.zip --model-lock runs/specter2_regression_preparation/model_lock.json --out runs/specter2_regression_round4
```

Tiếp tục cùng 5 outer folds, chọn tham số trong inner CV. Nếu vượt mục tiêu, replay quy tắc đã lưu
và báo seed 20261113. CSV chỉ là ứng viên để người dùng xem; không tự nộp Kaggle.
