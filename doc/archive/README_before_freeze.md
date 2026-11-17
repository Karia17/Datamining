# Datamining CO3029 — trạng thái tiếp tục trên Windows

**Đã đạt mục tiêu Kaggle Public 0.67: người dùng báo 0.67610 cho submission(8).csv, tương ứng bản xuất vòng 19.**
Tăng 0.00641 so với bản 0.66969 và 0.01825 so với baseline Public 0.65785.
Giữ [submission đạt 0.67610](runs/kaggle_public_0_67610/submission_public_0_67610.csv),
[điểm và hash](runs/kaggle_public_0_67610/feedback.json), cùng cấu hình trong thư mục đó.
CV local vẫn là 0.653772248 / 0.652226299; mục tiêu local >0.66600 chưa đạt.

Người dùng báo **Kaggle Public 0.66969** cho bản xuất từ vòng 12 (ảnh hiển thị tên submission(7).csv).
Bản local và hash được giữ trong [bằng chứng điểm Public](runs/kaggle_feedback_20261113/feedback.json).
Mục tiêu tiếp theo là Public 0.67; các ứng viên mới vẫn chọn bằng nested CV, không suy nhãn từ điểm Kaggle.

**Bản vòng 19 đã được người dùng nộp: [submission_next_067_20261113.csv](submission_next_067_20261113.csv).**
Vòng 19 title-only/SVR epsilon đạt S=0.653772248 / 0.652226299 trên hai seed, nhỉnh hơn vòng 12.
File có đúng 596 ID, 336 priority dương; OOF và replay đã xác minh. Public do người dùng báo: 0.67610.
Giữ nguyên [bản đã báo Public 0.66969](submission_best_20261113.csv).
Xem [báo cáo tối ưu tiếp](runs/kaggle_067_20261113/REPORT.md).

Mốc đối chiếu trước đó: đã nhận cả cache proximity và regression. Vòng 12 dùng target kết hợp gain/worthwhile
đạt **S=0.653069377** ở seed chính, **0.651774875** ở seed phụ; replay seed chính khớp byte.
Chưa đạt >0.66600. Có **1.786/3.090 abstract đã xác minh**; các mô hình SPECTER2 hiện vẫn dùng cache văn bản gốc.
Ứng viên để xem: [submission vòng 12](runs/specter2_recall_target_round12/submission_candidate.csv).
Xem [báo cáo regression và các vòng 5–8](runs/regression_analysis/REPORT.md) để đối chiếu lịch sử.
Bước tiếp theo và kết quả các vòng mới nằm trong [báo cáo tiếp tục](runs/continuation_analysis/REPORT.md)
và [trạng thái máy đọc được](runs/STATUS.json). API key OpenAlex cục bộ đã xác thực; chưa cần chạy lại Colab.

Đã nhận và đánh giá cache SPECTER2: vòng đầu tăng nhẹ, chưa đạt **S > 0.66600**.
Xem `runs/specter2_analysis/REPORT.md` để đối chiếu seed 20261111/20261113, replay và hai thử nghiệm CPU tiếp theo.
Đợt GPU regression đã hoàn tất. **SPECTER2_Regression_Colab.ipynb** và **specter2_regression_input.zip**
được giữ để tái lập; không cần chạy lại. [Hướng dẫn regression adapter](SPECTER2_REGRESSION_HUONG_DAN.md).

Đã chạy lại baseline trên Python 3.12.10: **S = 0.6469704980297439**.
Dữ liệu và folds khớp lịch sử, nhưng cache embedding và submission khác bản cũ;
chưa tái lập chính xác mốc **0.6472549303064479 / Public 0.65785**.
Lần chạy lặp trên cùng máy khớp embedding và submission byte-for-byte.
Xem `runs/baseline_repro/REPORT.md`, `verification.json` và `audit.json`.

Đã chuẩn bị **SPECTER2_Colab.ipynb** và **specter2_colab_input.zip**.
Làm theo [hướng dẫn SPECTER2](SPECTER2_HUONG_DAN.md); chọn GPU, Run all,
upload gói dữ liệu rồi mang `specter2_cache.zip` về máy để chạy `evaluate_specter2.py`.
Gói hiện có abstract đã xác minh cho 1.604/3.090 bài; thiếu abstract dùng title.

Mọi lần chạy mới phải ghi vào **runs/**; giữ nguyên bằng chứng trong **results/**.

## Thử nghiệm mở rộng lịch sử — không tìm được cải thiện ổn định

Đọc Bao_cao_thu_nghiem_mo_rong.md trước. Giữ bản Public 0.65785. Không mặc định nộp submission_candidate.csv: đó chỉ là winner của inner CV, không vượt kiểm định outer ổn định.

Cài requirements.txt trong Python 3.12. Đặt train.csv và test_clean.csv cạnh các script:

```bash
python prepare_embeddings.py --train train.csv --test test_clean.csv --cache cache
python advanced_search.py --train train.csv --test test_clean.csv --cache cache --out runs/new_baseline
python replicate_venue.py --train train.csv --test test_clean.csv --cache cache --out runs/new_replication
```

Hoặc chạy Advanced_Models_Colab.ipynb. Cần Internet tải encoder. Mọi revision encoder được ghim; dùng CPU, không cần GPU. File cache .npy phải được sinh từ đúng phiên bản trong requirements và đúng dữ liệu. Thời gian phụ thuộc máy, thường vài phút đến vài chục phút.

Results lưu scores theo fold, config theo fold, OOF predictions, manifests, diagnostics và submission từng family. Không có input data/model weights/cache trong ZIP. Baseline ở script là cấu hình final fixed; con số không được so trực tiếp với điểm của một quy trình tune baseline khác ở lịch sử.
