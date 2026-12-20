# Kiểm tra báo cáo theo từng chương

Rà ngày 11/12/2026 trên mã nguồn LaTeX trong `docs/rp`.

**Mức độ:** **[SAI]** sai so với code, dữ liệu hoặc chỗ khác trong báo cáo · **[THIẾU]** còn thiếu so với yêu cầu · **[XEM LẠI]** nên chỉnh hoặc cần người viết xác nhận

## Việc nên làm trước

1. Sửa công thức Q ở chương 4.
2. Sửa mô tả cách gom tiêu đề trùng, vai trò của venue và phần reproducibility ở chương 4.
3. Khai báo ở mục 4.5 việc dùng chung train và test cho itemset, clustering.
4. Đưa code itemset và clustering lên repo.
5. Sửa các câu sai ở mục 2.7 và 5.4.
6. Điền Abstract, thông tin nhóm, trích dẫn.

## Trang đầu và tài liệu tham khảo

| Mức | Vị trí | Vấn đề | Đề xuất |
|---|---|---|---|
| [THIẾU] | `frontmatter/abstract.tex` | Abstract đang trống. | Viết sau cùng: bài toán, cách làm, Q, R, S và nhận định chính. |
| [THIẾU] | `frontmatter/team_deliverables.tex` | Thiếu thành viên 2, 3, đóng góp của cả ba, tên đội Kaggle, URL repo, commit hash, mã submission, tên file CSV. | Nhóm điền. |
| [THIẾU] | `frontmatter/abbreviations.tex` | Chỉ có CV, EDA, LB. | Thêm TF-IDF, SVR, RBF, OOF, ASP, TP, TN, FP, FN, FPR, FNR. |
| [THIẾU] | `references/references.bib` | Chỉ có một mục là cuộc thi. | Thêm MiniLM, MPNet, SPECTER2, scikit-learn. |

## Chương 1: Problem Formulation

Số liệu và công thức khớp với code.

| Mức | Vị trí | Vấn đề | Đề xuất |
|---|---|---|---|
| [XEM LẠI] | `coverage_definition_note.tex` | Coverage được hiểu là recall theo trang Evaluation, chưa có xác nhận của giảng viên. | Hỏi giảng viên nếu đề bài còn chỗ định nghĩa khác. |

## Chương 2: Data Analysis

Các số về nhãn, venue, năm, dữ liệu thiếu và trùng, độ dài và từ khóa tiêu đề đã tính lại và khớp.

| Mức | Vị trí | Vấn đề | Đề xuất |
|---|---|---|---|
| [SAI] | `frequent_itemset_mining.tex`, dòng 159–162 | "matches all 77 of 77 Label = 1 rows" nghĩa là pattern bắt hết các bài nhãn 1, nhưng train có 903 bài nhãn 1. | Viết: "matches 77 rows in train.csv, all of which have Label 1". |
| [SAI] | `clustering_analysis.tex`, dòng 16 | Tỉ số silhouette ghi 1,6–1,9, nhưng từ bảng ngay dưới là 1,56–1,85. | Ghi "approximately 1.6–1.85", hoặc "1.56–1.85". |
| [XEM LẠI] | Mục itemset và clustering | Repo không có code cho hai phần này, nên số liệu không kiểm chứng hoặc tái lập được. Mới kiểm được các con số có khớp nhau trong nội bộ. | Đưa script lên repo và ghi lệnh chạy. |
| [XEM LẠI] | `frequent_itemset_mining.tex`, dòng 13 | Ghi "Eclat/Apriori", không rõ dùng thuật toán nào. | Ghi đúng thuật toán đã chạy. |
| [XEM LẠI] | `frequent_itemset_mining.tex`, bảng FP/FN | Nhiều luật chỉ dựa trên 5–8 bài. | Thêm một câu nói đây là mẫu nhỏ, chỉ để tham khảo. |
| [XEM LẠI] | `clustering_analysis.tex`, dòng 15–20 | Chọn k=6 dù silhouette cao nhất ở k=4, và mọi giá trị đều thấp (dưới 0,11). | Nói rõ các cụm tách yếu. |

## Chương 3: Insights

Chương này đã có nội dung (cập nhật lúc 19:58 ngày 11/12), trước đó mình báo là đang trống. Các số chính khớp với chương 2.

| Mức | Vị trí | Vấn đề | Đề xuất |
|---|---|---|---|
| [XEM LẠI] | `design_implications.tex`, dòng 12 | Viết như thể việc chỉ dùng tiêu đề xuất phát từ EDA. Thực tế lựa chọn này được chốt sau khi xem kết quả OOF (mục 5.5 và ghi chú trong `evaluate_title_focus.py`). | Thêm một câu nói rõ điều đó. |
| [XEM LẠI] | `observations.tex`, dòng 8, 11, 17 | Dựa trên số itemset và clustering chưa kiểm chứng được. | Đối chiếu lại sau khi có code. |
| [XEM LẠI] | `observations.tex` | Lặp lại khá nhiều số của chương 2. | Rút gọn, tập trung vào ý nghĩa cho thiết kế. |

## Chương 4: Solution Design and Implementation

| Mức | Vị trí | Vấn đề | Đề xuất |
|---|---|---|---|
| [SAI] | `ranking_and_threshold.tex`, dòng 50–60 | Công thức Q thiếu mẫu số, mâu thuẫn với chương 1 và code. | Q = Σ w_r·g_r / Σ w_r. |
| [SAI] | `preprocessing_representation.tex`, dòng 9–11 | Ghi gom tiêu đề trùng "using the paper ID". Code gom theo tiêu đề đã chuẩn hóa. Cách này cũng không ngăn được tiêu đề gần trùng. | Ghi "grouped by normalized title key" và chỉ nói về trùng chính xác. |
| [SAI] | `test_metadata_disclosure.tex`, dòng 32–34 | Ghi model có thể dùng "title and venue context" để xếp hạng. Model chỉ dùng tiêu đề. | Bỏ câu này. |
| [THIẾU] | `test_metadata_disclosure.tex` | Chưa khai báo itemset và clustering dùng chung train và test (3.090 bài). Chương 2 và 3 có nhắc, nhưng mục khai báo thì không. | Thêm một đoạn, nói rõ không dùng để dự đoán. |
| [SAI] | `reproducibility.tex`, dòng 67–68 | Ghi replay chạy 5 outer fold và 3 inner fold. Lệnh replay không chạy lại inner fold. | Mô tả đúng việc replay làm. |
| [SAI] | `reproducibility.tex`, dòng 36, 60, 63, 75 | Dùng `^` để xuống dòng. Ký tự này của cmd, trong khi các lệnh viết kiểu PowerShell. | Viết lệnh trên một dòng. |
| [SAI] | `reproducibility.tex`, dòng 95–96 | Ghi manifest lưu phiên bản thư viện và Python. `run_manifest.json` không lưu, `verification.json` mới lưu. | Chỉ đúng file. |
| [SAI] | `reproducibility.tex`, dòng 104–107 | `--allow-numerical-match` được mô tả cho replay, nhưng chỉ lệnh `predict` có. | Sửa thành `predict`. |
| [XEM LẠI] | `approach_overview.tex`, dòng 4 | Gọi là "learning-to-rank", thực chất là hồi quy rồi đặt ngưỡng. | Ghi nền tảng là regression, đúng như chương 3. |
| [THIẾU] | `approach_overview.tex`, `models.tex` | Chưa mô tả pipeline từ dữ liệu thô đến `id,priority` và chưa giải thích vì sao chọn các siêu tham số (còn TODO). | Bổ sung. |
| [XEM LẠI] | `preprocessing_representation.tex`, dòng 29–31 | Nói ghép hai vector thành 1.536 chiều, trong khi mục 4.3 nói tính hai kernel rồi lấy trung bình. | Ghi rõ vector được lưu ghép nhưng kernel tính riêng từng nửa. |
| [XEM LẠI] | `preprocessing_representation.tex`, dòng 55 | Công thức ghi σ+ε, code dùng max(σ, 1e-12). Ký hiệu ε cũng trùng với ε của SVR. | Sửa theo code. |

## Chương 5: Evaluation, Error Analysis, Fairness

Các bảng và ví dụ ở mục 5.4 đã đối chiếu với `oof.csv` và khớp.

| Mức | Vị trí | Vấn đề | Đề xuất |
|---|---|---|---|
| [SAI] | `error_analysis.tex`, dòng 168 | Ghi "baseline FPR 28.0%". 28,0% là của `inner_selected`, baseline là 30,9%. | Đổi chữ hoặc số. |
| [SAI] | `error_analysis.tex`, dòng 209 | Ghi "baseline FNR 22.8%". 22,8% là của `inner_selected`, baseline khoảng 22,9%. | Đổi chữ hoặc số. |
| [SAI] | `error_analysis.tex`, dòng 171 | "language 6/8" chỉ đúng khi không tính số nhiều. Tính cả số nhiều là 9/22, trong khi "rule 7/10" lại cần tính số nhiều. | Thống nhất một cách đếm và tính lại cả danh sách. |
| [SAI] | `error_analysis.tex`, dòng 212 | "automata 16/28", mình tính được 15/27. Có thể do khác cách tách từ. | Người viết kiểm tra lại. |
| [SAI] | `error_analysis.tex`, dòng 176 | "highest-scoring false positives in the supplied examples": `id=174` (7,48) thấp hơn `id=1763` và `id=109` ở nhóm sau. Chữ "supplied examples" đọc như ghi chú nháp. | Viết "Representative high-priority false positives". |
| [XEM LẠI] | `error_analysis.tex`, dòng 193 | "outside the annotator's core interest" là suy đoán. | Ghi là giả thuyết. |
| [XEM LẠI] | `error_analysis.tex`, dòng 218–219 | Ghi ba bài thiếu từ khóa argumentation, nhưng "Conflict-free Labellings" vốn là khái niệm argumentation. | Viết "lack the words *argumentation* or *ASP*". |
| [THIẾU] | Tên chương 5 | Có "Fairness" nhưng chưa bàn. FNR của LICS là 45,6%, của LPNMR là 3,2%. | Thêm một đoạn về chênh lệch giữa các venue. |
| [THIẾU] | Mục 5.1, 5.6 | Chưa mô phỏng tập 298 bài, hiện chỉ ghi là chưa làm. | Chạy lấy mẫu lại từ OOF, không cần train lại. |

## Chương 6: Conclusion

Đã sửa câu "Coverage is easier than relevance" ở `summary_of_findings.tex` (so sánh Q với R không cùng thang). Không còn điểm nào khác đang mở.

## Trình bày

| Mức | Vị trí | Vấn đề | Đề xuất |
|---|---|---|---|
| [SAI] | Bảng 2.13 (`tab:cluster-performance`) | Tràn lề, cột cuối "OOF S" bị cắt. | Rút ngắn tiêu đề cột hoặc dùng `\resizebox`. |
| [XEM LẠI] | Bảng cụm (`tab:cluster-themes`) và vài đoạn | Còn tràn lề nhẹ. | Giảm bề rộng cột. |
| [XEM LẠI] | Chương 4, mục 5.1–5.3 | Lặp công thức và cấu hình giữa các mục. | Dẫn chiếu thay vì viết lại. |
