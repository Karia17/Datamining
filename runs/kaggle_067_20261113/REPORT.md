# Tối ưu tiếp sau Public 0.66969

Điểm 0.66969 do người dùng cung cấp qua ảnh, file trên Kaggle tên submission(7).csv. Theo ngữ cảnh người dùng, tương ứng submission_best_20261113.csv; chưa có remote bytes để đối chiếu độc lập.
Bản local được giữ tại runs/kaggle_feedback_20261113/submission_public_0_66969.csv.
Không suy nhãn, membership hoặc mức đóng góp từng dòng từ phản hồi Kaggle. Tham số/ngưỡng chọn bằng inner CV; hai seed đều là CV phát triển.

| Run | Seed | Q | R | S |
|---|---:|---:|---:|---:|
| specter2_recall_target_round12 | 20261111 | 0.566549309 | 0.772491748 | 0.653069377 |
| specter2_recall_target_seed20261113 | 20261113 | 0.558047858 | 0.784364505 | 0.651774875 |
| specter2_aligned_round14 | 20261111 | 0.563235555 | 0.778134381 | 0.652892988 |
| specter2_average_round15 | 20261111 | 0.561926170 | 0.781296792 | 0.652465104 |
| specter2_epsilon_round16 | 20261111 | 0.565447733 | 0.771862817 | 0.652149210 |
| specter2_kernelridge_round17 | 20261111 | 0.560257534 | 0.780021174 | 0.651530260 |
| specter2_stable_round18 | 20261111 | 0.567298002 | 0.766831371 | 0.651723066 |
| specter2_title_focus_round19 | 20261111 | 0.567833394 | 0.771862817 | 0.653772248 |
| specter2_title_focus_seed20261113 | 20261113 | 0.558043145 | 0.785626335 | 0.652226299 |

- Vòng 14: đồng nhất target worthwhile/gain cho TF-IDF, MiniLM, MPNet và SPECTER2; bonus=0 là đối chứng.
- Vòng 15: trung bình các SVR gần nhau trước khi chọn trọng số/ngưỡng; mục tiêu giảm dao động do chọn tham số.
- Vòng 16: chọn epsilon 0.01/0.05/0.1 trong inner CV, giữ cùng kernel và các target bonus.
- Vòng 17: Kernel Ridge với alpha 0.03/0.1/0.3/1, target được trừ trung bình train fold; đối chứng squared loss trên cùng kernel.
- Vòng 18: phạt mức dao động của cải thiện S giữa inner folds với hệ số cố định 0.5; không cải thiện seed chính.
- Vòng 19: giới hạn quy trình ở title-only hoặc baseline. Hạn chế này được chọn sau khi quan sát OOF trước đó, không phải kiểm định độc lập. C/bonus/epsilon/trọng số/ngưỡng vẫn chọn trong inner CV.
- Không bổ sung dữ liệu test/nhãn ngoài; dùng nguyên cache đóng băng trước đây. Mọi preprocessing và chuẩn hóa fit trên train fold.
- Đã kiểm tra thay nhãn validation không đổi dự đoán và các điểm đầu/cuối của phép trộn.

**Ứng viên tiếp theo: submission_next_067_20261113.csv**
Đúng 596 ID test theo thứ tự; 336 priority dương, còn lại bằng 0. Tất cả hữu hạn, không âm.
Q/R/S tính lại từ OOF khớp. Replay khớp byte. Cấu hình cuối chọn bằng full-train inner CV.
So với bản 0.66969: 341 priority thay đổi; thêm 17 bài được chọn, bỏ 5 bài.
Chưa có điểm Kaggle cho ứng viên này; người dùng xem rồi nộp. Không thay bản đã đạt 0.66969.

Nguồn encoder đóng băng: https://huggingface.co/allenai/specter2, https://huggingface.co/allenai/specter2_regression, https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2, https://huggingface.co/sentence-transformers/all-mpnet-base-v2
Ứng viên title-only không dùng bộ abstract mở rộng. Metadata test chỉ dùng mã hóa từng tiêu đề và ghép ID; không fit trên test.
