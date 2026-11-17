# Huong dan sap xep Google Drive cho nhom CO3029

Tạo thư mục gốc `CO3029_NHOM_MODEL_FINAL` trên Drive. Hướng dẫn này là kế hoạch upload; chưa tạo hoặc upload gì lên Drive.

## 1. Cấu trúc đề xuất

```text
CO3029_NHOM_MODEL_FINAL/
  00_BAT_DAU_TAI_DAY                 [Google Doc: hướng dẫn ở mục 3]
  01_TAI_LIEU/
    01_TONG_QUAN_DU_AN.md
    02_HUONG_DAN_DOC_CODE.md
    03_HUONG_DAN_CHAY.md
    04_BAO_CAO_MODEL.md
    05_BAN_GIAO_NHOM.md
    Knowledge_Base.pdf
  02_CHAY_MODEL_COLAB/
    FINAL_MODEL_Colab.ipynb
    final_model_inputs.zip
    HUONG_DAN_CHAY_COLAB             [Google Doc: hướng dẫn ở mục 4]
  03_CODE_MODEL_TICH_HOP/
    model_only.zip
    HUONG_DAN_TICH_HOP               [Google Doc: nội dung handoff/model_only/README.md]
  04_BANG_KET_QUA_GOC/
    report_assets_0_67610/           [chép nguyên thư mục trong runs/]
    submission_next_067_20261113.csv
  05_BAO_CAO_NHOM/
    BAO_CAO_CHUNG                    [Google Doc: nhóm cùng viết]
    PHAN_CONG_VA_TIEN_DO             [Google Sheet: nhóm tự xác nhận]
    HINH_VA_BANG/
  06_KET_QUA_THANH_VIEN/
    EDA/
    ITEMSET_CLUSTERING/
    ERROR_ANALYSIS/
    METRIC_VALIDATION/
    MODEL/
```

Giữ nguyên tên notebook, ZIP và đường dẫn bên trong ZIP. Không cần giải nén ZIP đầu vào trên Drive. Với tài liệu Markdown, có thể tạo thêm Google Docs cùng tên để dễ đọc; giữ bản Markdown gốc để tra cứu liên kết tương đối trong repo. Liên kết tương đối trong bản Docs có thể không dùng được: thay bằng link Drive tương ứng khi biên tập.

## 2. File nguồn để upload

| Đích trên Drive | Nguồn trong repo |
|---|---|
| `01_TAI_LIEU/` | Năm file `doc/01_...md` đến `doc/05_...md` và `doc/Knowledge_Base.pdf` |
| `02_CHAY_MODEL_COLAB/FINAL_MODEL_Colab.ipynb` | `notebooks/FINAL_MODEL_Colab.ipynb` |
| `02_CHAY_MODEL_COLAB/final_model_inputs.zip` | `handoff/colab/final_model_inputs.zip` |
| `03_CODE_MODEL_TICH_HOP/model_only.zip` | `handoff/model_only.zip` |
| Nội dung `HUONG_DAN_TICH_HOP` | `handoff/model_only/README.md` |
| `04_BANG_KET_QUA_GOC/report_assets_0_67610/` | `runs/report_assets_0_67610/` |
| `04_BANG_KET_QUA_GOC/submission_next_067_20261113.csv` | `submissions/submission_next_067_20261113.csv` |

Không upload `.secrets/`, API key, `.venv/`, `__pycache__/`. Các file khác trong `runs/` chưa cần upload: ZIP đầu vào đã mang bộ bằng chứng cần cho verify/predict/replay. Gói Colab và gói model_only không thay thế bản repo đầy đủ dùng phát triển/kiểm thử.

## 3. Nội dung Google Doc 00_BAT_DAU_TAI_DAY

Model đã chốt để làm báo cáo. Model dùng tiêu đề bài báo và học nhãn train; Public 0.67610 do người dùng báo bằng ảnh, chưa kiểm tra bytes trên Kaggle.

Đọc tài liệu theo thứ tự:

1. Mọi người đọc `01_TONG_QUAN_DU_AN` và `05_BAN_GIAO_NHOM`.
2. Hai người model đọc tiếp `02_HUONG_DAN_DOC_CODE`, `04_BAO_CAO_MODEL` và code được notebook khôi phục.
3. Người metric/validation đọc `03_HUONG_DAN_CHAY`, phần protocol/metric trong `04_BAO_CAO_MODEL`, và `model/evaluation.py` sau khi notebook khôi phục code. Công cụ audit cũng nằm trong source notebook; bộ test integration đầy đủ cần repo.
4. Người EDA và người itemset/clustering + error analysis đọc mục bàn giao tương ứng trong `05_BAN_GIAO_NHOM`, lấy bảng gốc từ `04_BANG_KET_QUA_GOC`. Hai CSV dữ liệu nằm trong ZIP đầu vào; có thể lấy bản sao từ đó cho phân tích.

Muốn chạy model: mở `02_CHAY_MODEL_COLAB/HUONG_DAN_CHAY_COLAB`.

Muốn tích hợp vào code riêng: đọc `03_CODE_MODEL_TICH_HOP/HUONG_DAN_TICH_HOP`. Gói này chỉ cung cấp API model, yêu cầu bên gọi chuẩn bị dữ liệu/embedding và tự đánh giá, không phải bộ chạy một nút.

Viết báo cáo trong `05_BAO_CAO_NHOM`. Lưu sản phẩm mới vào khu vực vai trò tương ứng trong `06_KET_QUA_THANH_VIEN`; ví dụ `20261117_EDA_phan_bo_nhan_v01.png`. Giữ nguyên bảng gốc. Nhóm tự ghi tên, MSSV và đóng góp thật, không suy phần trăm từ artifact.

Model cuối không có itemset/clustering; nếu nhóm làm phần này thì trình bày như phân tích khám phá riêng. CV đã dùng trong phát triển, không gọi là untouched holdout. Không tiếp tục tối ưu, tạo cache mới hoặc nộp Kaggle trong quy trình bàn giao này.

## 4. Nội dung Google Doc HUONG_DAN_CHAY_COLAB

1. Tải `FINAL_MODEL_Colab.ipynb` và `final_model_inputs.zip` từ thư mục này về máy. Giữ nguyên tên ZIP.
2. Vào Google Colab, chọn File → Upload notebook, chọn notebook vừa tải. Có thể mở bản trên Drive bằng Colab nếu tài khoản có tùy chọn đó; lưu bản sao riêng trước khi sửa.
3. Chọn runtime CPU. Chọn Run all. Notebook cài môi trường Python 3.12 và thư viện, bước này cần Internet.
4. Khi notebook hỏi upload, chọn `final_model_inputs.zip`. Cách này không cần sửa đường dẫn hoặc mount Drive.
5. Mặc định notebook verify đầu vào, fit lại trên toàn train, tạo và kiểm chứng submission. Tải `submission.csv` và `co3029_final_outputs.zip` ở các cell download.
6. Nếu cần kiểm chứng evaluation theo fold, đặt `RUN_REPLAY=True` tại bước 6 rồi chạy lại. Dùng seed chính `20261111` để đối chiếu bản chốt; seed `20261113` chỉ là đánh giá phụ.
7. Upload gói output vào thư mục vai trò trong `06_KET_QUA_THANH_VIEN`, đặt tên ngoài Drive như `20261117_METRIC_replay_seed20261111_v01.zip`. Không ghi đè bản gốc ở `04_BANG_KET_QUA_GOC`.

Predict = fit toàn train và dự đoán test. Replay = fit lại theo các fold/rule đã lưu, tính Q/R/S và OOF rồi refit cuối; không chạy lại tìm tham số.

Submission chốt có 596 dòng, cột `id,priority`, đúng thứ tự ID test, 336 priority dương và 260 bằng 0. Dùng kết quả kiểm chứng của notebook để xác nhận; các số đếm riêng lẻ chưa chứng minh CSV khớp hoàn toàn.

Luồng notebook đã được kiểm tra trên local; chưa chạy trực tiếp trên Colab/Linux và chưa kiểm tra cài môi trường qua mạng. Nếu gặp lỗi, giữ thông báo và file chẩn đoán; không sửa hash mong đợi để bỏ qua kiểm chứng. Có thể chạy cell download để lấy output đã sinh sau lỗi.

## 5. Chia sẻ và tiến độ

Chia sẻ cho bốn thành viên còn lại bằng email cụ thể. Có thể đặt quyền Viewer cho thư mục gốc để giữ bản gốc, rồi cấp Editor riêng cho `05_BAO_CAO_NHOM` và `06_KET_QUA_THANH_VIEN`. Thành viên chạy trên bản sao notebook của mình. Nếu Drive của nhóm áp dụng hạn chế quyền kế thừa, dùng hai thư mục gốc riêng: tài liệu gốc chỉ đọc và khu vực làm việc chung được sửa.

Sheet tiến độ nên có các cột: `Ho ten`, `MSSV`, `Vai tro`, `Dau viec`, `Link san pham`, `Trang thai`, `Nguoi kiem tra`, `Ghi chu`. Nhóm tự điền danh tính và phân công.

Sau upload, thêm các link Drive thực tế vào Google Doc bắt đầu để thành viên không phải dò thư mục. Kiểm tra bằng tài khoản thành viên rằng tài liệu đọc được và bản sao notebook chạy được.
