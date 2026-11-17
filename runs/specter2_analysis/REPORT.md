# SPECTER2 — kết quả sau khi nhận cache Colab

**Chưa đạt mục tiêu S > 0.66600. Vòng đầu tăng nhẹ trên cả hai seed; hai mở rộng CPU chưa tốt hơn.**

| Thử nghiệm | Seed | Phương án | S mean | Chênh baseline | Fold thắng |
|---|---:|---|---:|---:|---:|
| specter2_round1 | 20261111 | baseline | 0.646970498 | +0.000000000 | 0/5 |
| specter2_round1 | 20261111 | inner_selected | 0.648919401 | +0.001948903 | 3/5 |
| specter2_round1 | 20261111 | title_abstract | 0.651042033 | +0.004071535 | 4/5 |
| specter2_round1 | 20261111 | title_only | 0.650248748 | +0.003278250 | 3/5 |
| specter2_seed20261113 | 20261113 | baseline | 0.646799441 | +0.000000000 | 0/5 |
| specter2_seed20261113 | 20261113 | inner_selected | 0.650041581 | +0.003242140 | 3/5 |
| specter2_seed20261113 | 20261113 | title_abstract | 0.647569490 | +0.000770049 | 3/5 |
| specter2_seed20261113 | 20261113 | title_only | 0.650041581 | +0.003242140 | 3/5 |
| specter2_joint_round2 | 20261111 | baseline | 0.646970498 | +0.000000000 | 0/5 |
| specter2_joint_round2 | 20261111 | inner_selected | 0.647077061 | +0.000106563 | 3/5 |
| specter2_joint_round2 | 20261111 | title_abstract | 0.646405555 | -0.000564943 | 3/5 |
| specter2_joint_round2 | 20261111 | title_only | 0.647746188 | +0.000775690 | 3/5 |
| specter2_author_round3 | 20261111 | baseline | 0.646970498 | +0.000000000 | 0/5 |
| specter2_author_round3 | 20261111 | inner_selected | 0.643536384 | -0.003434114 | 2/5 |
| specter2_author_round3 | 20261111 | title_abstract | 0.647897685 | +0.000927187 | 3/5 |
| specter2_author_round3 | 20261111 | title_only | 0.643527332 | -0.003443166 | 2/5 |

## Kiểm tra và diễn giải

- Cache từ Tesla T4 hợp lệ, đúng 3.090 ID/split; hash khớp lần chạy của người dùng.
- Tính lại Q/R/S từ OOF khớp kết quả lưu. Mọi submission đều đúng 596 ID, thứ tự, priority hữu hạn và không âm.
- Replay vòng đầu từ cấu hình đã lưu: fold scores, OOF và submission_candidate.csv khớp byte.
- Full-train inner CV vòng đầu chọn title-only: SVR C=3, gamma_factor=1, nhánh SPECTER2 25%, baseline 75%, threshold=-0.3.
- Dòng title_abstract có S cao nhất ở seed chính nhưng không phải cấu hình được full-train inner CV chọn. Không chọn ứng viên chỉ dựa vào outer maximum.
- Khi giữ rule title-only để thay văn bản bằng abstract, S chính=0.647184271 và seed phụ=0.641863428: chưa chứng minh abstract hiện có giúp ổn định.
- Joint kernel và author kernel đều kém quy trình vòng đầu; không chạy thêm seed cho hai hướng này trong vòng hiện tại.
- Các fold đã được dùng để phát triển; hai seed không phải hai test độc lập. Chưa có điểm Kaggle mới.
- Giữ results/submission_retained.csv Public 0.65785. Ứng viên mới chỉ để người dùng xem, không tự nộp.

## Tiếp theo

Đã chuẩn bị SPECTER2_Regression_Colab.ipynb và specter2_regression_input.zip, giữ nguyên văn bản và base model,
chỉ thay adapter proximity bằng regression để kiểm chứng tác động. Adapter được ghim revision; đã chạy thử 3 bài trên CPU.
Người dùng chạy GPU trên Colab rồi trả specter2_regression_cache.zip. Xem SPECTER2_REGRESSION_HUONG_DAN.md.
Nguồn chính thức: https://huggingface.co/allenai/specter2_regression . Chưa có điểm của adapter mới trên dataset.
Khi nhận cache: đánh giá cùng folds/grid, tiếp tục phân tích OOF; nếu vượt mốc thì replay và báo seed 20261113.
