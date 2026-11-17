# Datamining CO3029

Dự án gợi ý và xếp hạng bài báo khoa học cho một nhà nghiên cứu. Tiếp tục tối ưu từ baseline đã có, với mục tiêu **S trung bình chưa làm tròn trên 5 outer folds cố định > 0.66600**. Chạy đánh giá và tối ưu trong VS Code trên Windows. Dùng Colab GPU theo từng đợt để tạo embedding mới, do người dùng chủ động chạy.

## 1. Bắt đầu trên Windows

Chạy từ thư mục gốc chứa `train.csv`, `test_clean.csv`, `requirements.txt` và các script baseline. Dùng môi trường `.venv` hiện có nếu đúng Python 3.12 và các dependency đã được cài.

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Nếu thiếu Python 3.12, báo người dùng cài bản 64-bit. Dùng trực tiếp `.\.venv\Scripts\python.exe` khi gọi các script từ PowerShell.

## 2. Tái lập baseline

- Kiểm tra đúng **2.494 bài train** và **596 bài test**, cùng SHA-256 của hai CSV trong `results/run_manifest.json`. Train có nhãn `Label` từ 1 đến 5. Đọc ID dưới dạng chuỗi.
- Baseline là **40% TF-IDF + Ridge, 50% MiniLM + SVR, 10% MPNet + SVR**, trộn z-score với ngưỡng chọn bài **−0.30**. Mốc tham chiếu là **S nội bộ 0.647255** và **Kaggle Public 0.65785**.
- Chạy trên CPU. Lần đầu `prepare_embeddings.py` cần mạng để tải encoder theo revision đã ghim. Ghi kết quả chạy mới vào `runs/baseline_repro` để bảo toàn bằng chứng trong `results/`.

```powershell
.\.venv\Scripts\python.exe prepare_embeddings.py --cache cache
.\.venv\Scripts\python.exe advanced_search.py --train train.csv --test test_clean.csv --cache cache --out runs/baseline_repro
```

So dòng `baseline` trong `comparison.csv` và `fold_scores.csv` mới với bản trong `results/`. Đối chiếu `runs/baseline_repro/submission_baseline.csv` với `results/submission_retained.csv`, bản giữ lại từ submission đạt 0.65785. Nếu hai file khác SHA-256, kiểm tra ID, tập bài được chọn, thứ tự xếp hạng và sai lệch `priority`. Ghi rõ phần tái lập được và phần còn sai khác.

## 3. Giữ cách chấm cố định

- Dùng `metric` trong `optimize_ensemble.py` và các split trong `results/fold_manifest.json`. Chấm Q, R, S riêng từng outer fold, rồi lấy trung bình S. Nhóm tiêu đề trùng sau chuẩn hóa ở cùng fold.
- Fit TF-IDF, chuẩn hóa, mô hình và các phép biến đổi học từ dữ liệu trong train fold tương ứng. Chọn siêu tham số, trọng số ensemble và ngưỡng trong inner CV.
- So chênh lệch S theo từng fold với baseline. Dùng seed `20261113` để kiểm tra độ ổn định và báo điểm riêng. Các fold đã được xem qua trong quá trình phát triển cung cấp điểm CV phát triển.
- Classification, Hybrid Kernel Ridge và bộ chọn bài kết hợp từng kém baseline trên outer CV. Venue interactions từng tăng khoảng 0.0026 trên seed chính rồi giảm ở seed khác. Xem [báo cáo thử nghiệm mở rộng](Bao_cao_thu_nghiem_mo_rong.md) trước khi lặp lại các hướng này.

## 4. Chuẩn bị Colab và tối ưu tiếp

1. Ghép abstract công khai theo DOI hoặc tiêu đề đã đối chiếu. Lưu nguồn, tỷ lệ ghép và dùng tiêu đề cho bài thiếu abstract. Tuân thủ [Knowledge Base CO3029](https://app.notion.com/p/404fdad73537815b88d2dca00f2eb1cf), khai báo nguồn ngoài và mọi cách dùng metadata test.
2. Chuẩn bị notebook Colab GPU tạo hai bộ embedding SPECTER2 **title-only** và **title + abstract**. Notebook và cache mới là phần cần triển khai. Người dùng mở Colab, bấm **Run all** và đưa cache về dự án. Lưu cache theo từng phần để tiếp tục sau khi phiên bị ngắt, kèm ID, split, revision encoder và cấu hình mã hóa.
3. Dùng cùng Ridge hoặc SVR để đo phần đóng góp của abstract, rồi thử đưa nhánh có lợi vào ensemble baseline. Dựa trên dự đoán ngoài fold để phân tích lỗi chọn bài và xếp hạng, rồi triển khai thử nghiệm tiếp theo. Dùng lại cache giữa các vòng.
4. Lưu cấu hình, Q/R/S từng fold, dự đoán ngoài fold, kết quả và bước tiếp theo sau mỗi vòng vào `runs/`. Khi cần thêm một đợt GPU, chuẩn bị đúng notebook và dữ liệu cho người dùng, đồng thời tiếp tục các thí nghiệm có thể chạy trên máy.

## 5. Điều kiện hoàn thành

Khi **S nội bộ > 0.66600**, chạy lại từ cấu hình đã lưu, báo kết quả trên seed chính và seed kiểm tra, rồi xuất CSV `id,priority` có đúng 596 ID test theo thứ tự, với priority hữu hạn và không âm. Nếu còn dưới mốc, tiếp tục các thử nghiệm có căn cứ và lưu trạng thái khi có việc cần người dùng hỗ trợ.

Kaggle là bước xác nhận riêng. Chuẩn bị ứng viên để người dùng xem trước khi nộp. Giới hạn người dùng cung cấp là 3 lượt nộp mỗi ngày. Chỉ học từ nhãn train. Tuyệt đối tránh truy tìm nhãn test ẩn, suy ra Public/Private membership hoặc dùng phản hồi Kaggle để suy nhãn.
