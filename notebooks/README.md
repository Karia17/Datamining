# Notebook chạy model và tạo cache

## Chạy model cuối

Mở [FINAL_MODEL_Colab.ipynb](FINAL_MODEL_Colab.ipynb) trên Colab, chọn Run all và upload [final_model_inputs.zip](../handoff/colab/final_model_inputs.zip) khi được hỏi. Notebook dùng CPU, chứa code model hiện hành, kiểm tra đầu vào, refit và tải CSV. Bật `RUN_REPLAY=True` để đánh giá lại 5 folds theo rule đã lưu.

Hướng dẫn và phạm vi kiểm chứng ở [handoff/colab/README.md](../handoff/colab/README.md). Notebook kèm ZIP đầu vào, không nhúng trực tiếp các cache lớn vào `.ipynb`. ZIP bị Git ignore và cần chuyển riêng cho người nhận.

## Tạo cache SPECTER2 khi thiếu

Hai đợt tạo cache đã chạy xong. Model cuối dùng cache có sẵn; không cần chạy lại các notebook GPU dưới đây để refit hoặc viết report.

| Notebook | Gói upload | Cache tải về, đặt trong `cache/` |
|---|---|---|
| [SPECTER2_Colab.ipynb](SPECTER2_Colab.ipynb) | `colab_inputs/specter2_colab_input.zip` | `specter2_cache.zip` |
| [SPECTER2_Regression_Colab.ipynb](SPECTER2_Regression_Colab.ipynb) | `colab_inputs/specter2_regression_input.zip` | `specter2_regression_cache.zip` |

Hai notebook mã hóa title-only và title+abstract bằng encoder pretrained đóng băng. Model đã chốt chỉ đọc title-only. Gói đầu vào tạo embedding không có nhãn train/test; gói `final_model_inputs.zip` để huấn luyện model cuối có nhãn train. Xem [tạo cache](../doc/colab/HUONG_DAN_TAO_CACHE.md) và [chạy model](../doc/03_HUONG_DAN_CHAY.md).

[Advanced_Models_Colab.ipynb](../archive/Advanced_Models_Colab.ipynb) đã chuyển vào archive, thuộc thử nghiệm baseline lịch sử.
