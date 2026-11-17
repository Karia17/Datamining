# Tạo cache SPECTER2 bằng Colab

[Danh mục tài liệu](../README.md) · [Chạy local](../03_HUONG_DAN_CHAY.md)

Hai ZIP đã có trong `cache/`, nên hiện không cần chạy lại Colab. Hướng dẫn này dùng khi cần dựng lại cache trên máy khác. Model đã chốt; không lấy thêm abstract hay tìm tham số trong quy trình này.

## 1. Chọn đúng bộ file

| Adapter | Notebook trong `notebooks/` | ZIP đầu vào trong `colab_inputs/` | Kết quả đặt trong `cache/` |
|---|---|---|---|
| Proximity | [SPECTER2_Colab.ipynb](../../notebooks/SPECTER2_Colab.ipynb) | [specter2_colab_input.zip](../../colab_inputs/specter2_colab_input.zip) | `specter2_cache.zip` |
| Regression | [SPECTER2_Regression_Colab.ipynb](../../notebooks/SPECTER2_Regression_Colab.ipynb) | [specter2_regression_input.zip](../../colab_inputs/specter2_regression_input.zip) | `specter2_regression_cache.zip` |

Hai adapter dùng cùng văn bản và SPECTER2 base, khác adapter/revision. Locks ở [specter2_preparation](../../runs/specter2_preparation/) và [specter2_regression_preparation](../../runs/specter2_regression_preparation/).

## 2. Chạy lần lượt cho từng adapter

1. Upload notebook tương ứng lên Google Colab.
2. Chọn Runtime → Change runtime type → **T4 GPU**.
3. Chọn **Run all**, cho phép mount Google Drive.
4. Khi được hỏi, upload đúng ZIP đầu vào; không upload nhãn train/test.
5. Tải ZIP kết quả, đặt đúng đường dẫn `cache/`. Nếu đã có cache chốt, giữ bản đó và đối chiếu bản mới riêng trước khi thay thế.
6. Kiểm chứng local:

```powershell
.\.venv\Scripts\python.exe run_model.py verify
```

Để refit/replay, dùng [file 03](../03_HUONG_DAN_CHAY.md). Không chạy lại search hoặc lệnh thử nghiệm cũ trong archive.

## 3. Checkpoint và lỗi setup

Checkpoint proximity nằm trong `MyDrive/CO3029_specter2_cache/<fingerprint>/`; regression dùng fingerprint riêng. Nếu bị ngắt, mở đúng notebook, upload cùng ZIP, mount cùng Drive và Run all.

Checkpoint chỉ dùng lại khi fingerprint khớp dữ liệu, revision, mã encoder, cấu hình và môi trường. Mỗi shard chứa tối đa 128 bài. Không trộn shard của hai adapter hoặc fingerprint khác nhau.

Notebook dùng `virtualenv` thay cách setup cũ bị lỗi ensurepip. Bản proximity dùng `/content/specter2_env_v2`. Khi setup lỗi, đọc log ngay phía trên lỗi; upload lại notebook từ repo nếu đang dùng bản cũ trên Colab.

## 4. Dữ liệu và kiểm chứng

Gói lịch sử có 3.090 records, gồm 1.604 abstract đã xác minh (train 1.302, test 302). Notebook tạo cả `title_only` và `title_abstract`, dùng CLS pooling, tối đa 512 tokens, vector float32 768 chiều. Pipeline cuối chỉ nạp **title_only**.

Gói input không chứa nhãn; encoder không fine-tune bằng nhãn cuộc thi. Có abstract trong gói lịch sử không có nghĩa submission cuối dùng abstract. Provenance/locks và cấu hình encode giữ trong ZIP và các run chuẩn bị.

Thay GPU/thư viện có thể làm khác fingerprint và bytes. Không sửa hash mong đợi để báo tái lập thành công; dùng cache chốt để tái lập chính xác. Bối cảnh hai đợt Colab cũ ở [kho lưu trữ](../archive/README.md).
