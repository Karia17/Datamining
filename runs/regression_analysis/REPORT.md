# Regression adapter và các thử nghiệm tiếp theo — 2026-11-13

**Chưa đạt S > 0.66600. Kết hợp hai adapter có S phát triển cao nhất trong đợt này, nhưng mức tăng còn nhỏ.**

| Quy trình chọn bằng inner CV | Seed 20261111 | Seed 20261113 |
|---|---:|---:|
| Baseline cố định trên Windows | 0.646970498 | 0.646799441 |
| Proximity adapter, vòng 1 | 0.648919401 | 0.650041581 |
| Regression adapter, vòng 4 | 0.650846281 | 0.648754795 |
| PCA whitening, vòng 5 | 0.651270008 | Chưa chạy |
| Kết hợp hai adapter, vòng 6 | **0.651541607** | **0.649558726** |
| TF-IDF abstract + title bigrams, vòng 7 | 0.645185438 | Chưa chạy |
| Tách chọn bài / xếp hạng, vòng 8 | 0.651292462 | Chưa chạy |

S chính của vòng 8 ở bảng được hiển thị làm tròn; số chính xác nằm trong comparison_all.csv.
Mốc mục tiêu dùng S chưa làm tròn. Không kết luận đạt mục tiêu từ fold riêng lẻ.

## Những gì đã kiểm tra

- Cache regression có đúng hai bộ 3.090 × 768, ghép `(split,id)`, hash/revision/model lock hợp lệ, sinh trên Tesla T4.
- Quy trình và folds seed chính giữ nguyên manifest lịch sử; tham số, trọng số và ngưỡng chọn bằng inner CV.
- PCA chỉ fit trong train fold. Abstract TF-IDF cũng chỉ fit vocabulary/IDF trong train fold.
- Tính lại Q/R/S từ OOF và kiểm tra mọi CSV: đúng 596 ID test theo thứ tự, priority hữu hạn và không âm.
- Replay vòng 6 từ cấu hình đã lưu: `fold_scores.csv`, `oof.csv`, `submission_candidate.csv` khớp byte.
- Kiểm thử các mô hình: đổi nhãn validation không làm đổi dự đoán; kiểm tra cache hỏng/trùng ID vẫn qua.

## Diễn giải

Regression adapter cải thiện lựa chọn bài ở seed chính, nhưng không vượt proximity ở seed phụ.
Nhánh title-only kết hợp adapter đạt 0.651541607 / 0.651102021; toàn quy trình chọn nhánh trong inner CV
đạt 0.651541607 / 0.649558726. Hai đại lượng này không được đánh đồng.

Vòng 6 tốt nhất quan sát trên seed chính sau nhiều thử nghiệm; đây là kết quả phát triển có thiên lệch lựa chọn,
không phải ước lượng độc lập. Không dùng nhãn test, Public/Private membership hay phản hồi Kaggle để chọn cấu hình.

Full-train inner CV vòng 6 chọn nhánh title-only: SVR C=3, kernel 25% proximity + 75% regression,
gamma factor=1; trộn 50% nhánh này + 50% baseline, ngưỡng z-score=-0.4.
Ứng viên để xem: `runs/specter2_dual_round6/submission_candidate.csv`.
Giữ `results/submission_retained.csv` Public 0.65785; chưa nộp Kaggle hay tự thay file giữ lại.

## Bổ sung nguồn ngoài và việc tiếp theo

Semantic Scholar bổ sung 10 abstract qua ID/DOI, có title chuẩn hóa khớp và năm lệch không quá 1.
Tổng ở bản mở rộng là 1.614/3.090; nguồn trả HTTP 429 ở batch tiếp theo nên đã dừng.
Bản mở rộng nằm trong `runs/abstract_expansion/`; các model trong bảng vẫn dùng 1.604 abstract ban đầu.
Không tạo cache GPU mới chỉ cho 10 bài; chờ mở rộng đáng kể rồi đối chứng riêng tác động dữ liệu.

Người dùng đã chọn cấu hình API key OpenAlex cục bộ trong `.secrets/openalex_api_key.txt` (ignored by Git).
Script gửi Authorization header, không đặt key vào URL/log/ZIP. Dữ liệu cũ trong `runs/specter2_preparation/` giữ nguyên.

Sau khi key được lưu:

```powershell
.\.venv\Scripts\python.exe -u prepare_specter_inputs.py --require-key --out runs/openalex_expansion --max-search 4000
```

Đối chiếu DOI/title/year, lưu nguồn và tỷ lệ ghép; hợp nhất bổ sung với nguồn Semantic Scholar đã xác minh.
Thử lexical trên máy trước, chỉ chuẩn bị Colab mới nếu văn bản bổ sung đủ hữu ích.
Nếu hướng mới vượt mục tiêu thì replay cấu hình và báo seed 20261113.

Nguồn: https://api.semanticscholar.org/api-docs/graph và https://help.openalex.org/api/authentication/.
