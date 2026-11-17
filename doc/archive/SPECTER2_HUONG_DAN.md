# SPECTER2 — đợt Colab đầu tiên

> Đã hoàn tất đợt tạo cache này. Model đã chốt Public 0.67610; xem [tái lập model cuối](../REPRODUCE.md). Notebook hiện ở `notebooks/SPECTER2_Colab.ipynb`, ZIP upload ở `colab_inputs/specter2_colab_input.zip`. Các lệnh output lịch sử bên dưới dùng tên thư mục đã tồn tại: khi tái lập phải chọn tên mới trong `runs/`. Chạy lệnh local từ thư mục gốc project.

## Chạy trên Colab

**Bản sửa setup:** notebook dùng `virtualenv` để tự cấp pip, không gọi `python -m venv`
hoặc `apt-get install python3-venv`. Cách này tránh bước ensurepip bị thiếu trong một số
runtime Colab. Môi trường mới là `/content/specter2_env_v2`, tách khỏi thư mục tạo dở ở bản cũ.
Nếu đã mở bản cũ trên Colab, upload lại notebook mới từ project; sửa file local không cập nhật tab Colab.
Gói `specter2_colab_input.zip` vẫn dùng lại được. Nếu setup lỗi, toàn bộ output được in ngay phía trên lỗi.

1. Mở `SPECTER2_Colab.ipynb` bằng Google Colab (File → Upload notebook).
2. Chọn Runtime → Change runtime type → **T4 GPU**.
3. Chọn **Run all**, cho phép mount Google Drive.
4. Khi notebook yêu cầu upload, chọn **specter2_colab_input.zip**. Không cần upload train/test hay nhãn.
5. Chạy xong sẽ tải `specter2_cache.zip`. Đặt ZIP vào `cache/specter2_cache.zip` trong project.

Checkpoint nằm trong `MyDrive/CO3029_specter2_cache/<fingerprint>/`, mỗi nhánh lưu từng 128 bài.
Nếu phiên bị ngắt: mở lại notebook, upload cùng gói dữ liệu, mount cùng Drive và Run all.
Checkpoint chỉ dùng lại khi dữ liệu, revision, mã encoder, cấu hình và môi trường khớp.
Nếu đổi GPU/môi trường, notebook tạo thư mục mới để tránh trộn embedding khác cấu hình.

## Dữ liệu và encoder

- 3.090 records; chỉ metadata và abstract công khai, không có nhãn trong gói Colab.
- 1.604 abstract đã xác minh: train 1.302/2.494, test 302/596 (tổng 51,91%).
- Nguồn OpenAlex. DOI được đối chiếu thêm tiêu đề chuẩn hóa và năm lệch không quá 1.
  Tìm theo tiêu đề chỉ nhận kết quả duy nhất có title khớp và năm phù hợp.
- 1.486 bài còn lại dùng title-only. Hạn mức truy vấn của nguồn làm việc tìm bổ sung chưa đầy đủ;
  đây là coverage của đợt đầu, không phải kết luận các bài còn lại không có abstract công khai.
- Không dùng authors/venue/year làm đặc trưng SPECTER2. Year chỉ dùng xác minh kết quả ghép.
  Metadata test chỉ dùng tìm văn bản công khai và encode độc lập từng bài; không fit trên test.
- `allenai/specter2_base` + proximity adapter `allenai/specter2`, revision trong `model_lock.json`.
  Dùng CLS pooling, tối đa 512 tokens, float32; hai nhánh `title_only` và `title_abstract`.
  Dùng cùng quy tắc nối `title + [SEP] + abstract`; khi thiếu abstract hai nhánh có cùng đầu vào.
- Cache có ID dạng chuỗi, split, hash từng shard, hash văn bản, revision và phiên bản package.

Nguồn: [SPECTER2 model card](https://huggingface.co/allenai/specter2),
[OpenAlex API](https://help.openalex.org/api/),
[Knowledge Base CO3029](https://app.notion.com/p/404fdad73537815b88d2dca00f2eb1cf).
Raw API responses và thông tin lỗi nằm trong `runs/specter2_preparation/` để audit.

## Khi cache về máy

```powershell
.\.venv\Scripts\python.exe evaluate_specter2.py --cache-zip cache/specter2_cache.zip --out runs/specter2_round1
.\.venv\Scripts\python.exe evaluate_specter2.py --cache-zip cache/specter2_cache.zip --out runs/specter2_seed20261113 --seed 20261113
```

Script kiểm tra hash và ghép `(split,id)`; không tin thứ tự hàng trong shard.
Seed chính đọc trực tiếp outer/inner splits từ `results/fold_manifest.json`.
Ridge/SVR, trọng số nhánh mới và ngưỡng được chọn bằng inner CV; baseline giữ cố định.
Hai nhánh có cùng grid. `abstract_same_title_rule` áp đúng cấu hình được chọn cho title-only
sang nhánh abstract để phân biệt ảnh hưởng văn bản với việc tune cấu hình riêng.
`inner_selected` đánh giá quy trình chọn giữa baseline và hai nhánh trong inner CV.

Lưu Q/R/S, chênh lệch theo fold, OOF, cấu hình và submission ứng viên trong output.
Đối chiếu baseline Windows hiện tại **0.6469704980297439**, đồng thời báo mốc lịch sử
**0.6472549303064479**. Không thay bản retained Public 0.65785 tự động.

Nếu vượt mục tiêu S chưa làm tròn > 0.66600, replay cấu hình trước khi kết luận:

```powershell
.\.venv\Scripts\python.exe evaluate_specter2.py --cache-zip cache/specter2_cache.zip --out runs/specter2_round1_replay --replay runs/specter2_round1
```

Sau đó đối chiếu CSV, điểm từng fold và báo seed kiểm tra. Nếu chưa đạt, phân tích OOF
và tiếp tục thử nghiệm có giả thuyết rõ. CSV ứng viên luôn để người dùng xem trước khi nộp.

## Kiểm thử đã thực hiện

- Chạy encoder thật trên CPU với bài có và thiếu abstract; kiểm tra adapter active và embedding 768 chiều.
- Kiểm tra ghép cache đảo hàng, giữ ID có số 0 đầu; từ chối shard hỏng, trùng ID hoặc cache chưa đủ.
- Kiểm tra thay nhãn validation không làm đổi dự đoán.
- Compile toàn bộ code cells. Chưa chạy trực tiếp notebook trên Colab GPU; bước này cần người dùng thực hiện.
