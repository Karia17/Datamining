# Notebook và cache GPU

Hai đợt SPECTER2 đã chạy xong và cache đã được kiểm tra. Model cuối chạy CPU từ cache; không cần chạy lại Colab khi viết report.

| Notebook | Gói upload | Cache tải về, đặt ở gốc repo |
|---|---|---|
| [SPECTER2_Colab.ipynb](SPECTER2_Colab.ipynb) | `colab_inputs/specter2_colab_input.zip` | `specter2_cache.zip` |
| [SPECTER2_Regression_Colab.ipynb](SPECTER2_Regression_Colab.ipynb) | `colab_inputs/specter2_regression_input.zip` | `specter2_regression_cache.zip` |

Hai notebook mã hóa title-only và title+abstract bằng encoder pretrained đóng băng. Model đã chốt chỉ đọc nhánh title-only. Gói Colab không có nhãn train/test. Hướng dẫn chi tiết ở [doc/colab](../doc/colab/) và [tái lập](../doc/REPRODUCE.md).

[Advanced_Models_Colab.ipynb](Advanced_Models_Colab.ipynb) thuộc thử nghiệm baseline lịch sử; không phải notebook tạo submission 0.67610.
