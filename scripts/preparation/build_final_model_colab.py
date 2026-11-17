"""Đóng gói model đã chốt thành notebook Colab và ZIP đầu vào có sẵn."""
import base64
import ast
import argparse
import io
import json
from pathlib import Path
import textwrap
import zipfile


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/FINAL_MODEL_Colab.ipynb"
INPUTS = ROOT / "handoff/colab/final_model_inputs.zip"


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source, metadata=None):
    source = textwrap.dedent(source).strip() + "\n"
    return {
        "cell_type": "code", "metadata": metadata or {},
        "source": source.splitlines(True), "execution_count": None, "outputs": [],
    }


def refresh_source():
    """Cập nhật code nhúng trong notebook, giữ nguyên ZIP dữ liệu/cache."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"]
                if cell["cell_type"] == "code" and "SOURCE_ZIP_BASE64 =" in "".join(cell["source"]))
    source = "".join(cell["source"])
    assignments = ast.parse(source).body
    names = next(ast.literal_eval(node.value) for node in assignments
                 if isinstance(node, ast.Assign) and node.targets[0].id == "SOURCE_FILES")
    if "scripts/validation/workflow_checks.py" not in names:
        names.append("scripts/validation/workflow_checks.py")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.writestr(name, (ROOT / name).read_bytes())
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    lines = []
    for line in source.splitlines(True):
        if line.startswith("SOURCE_ZIP_BASE64 ="):
            line = f"SOURCE_ZIP_BASE64 = {encoded!r}\n"
        elif line.startswith("SOURCE_FILES ="):
            line = f"SOURCE_FILES = {names!r}\n"
        lines.append(line)
    cell["source"] = lines
    cell["outputs"] = []
    cell["execution_count"] = None
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {len(names)} source files; input ZIP unchanged.")


def build():
    # Không thay thế bản đóng gói đã có hoặc chạm vào cache/run gốc.
    for output in [NOTEBOOK, INPUTS]:
        if output.exists():
            raise FileExistsError(f"Output đã tồn tại: {output}")
    config = json.loads((ROOT / "config/final_model.json").read_text(encoding="utf-8"))
    source_files = [
        "run_model.py", "requirements.txt", "optimize_ensemble.py",
        "evaluate_specter2.py", "evaluate_dual_adapter.py",
        "evaluate_kernel_loss.py", "evaluate_title_focus.py",
        "scripts/validation/project_support.py",
        "scripts/validation/workflow_checks.py",
        "scripts/validation/export_kaggle_candidate.py",
    ]
    source_files += [path.relative_to(ROOT).as_posix() for path in sorted((ROOT / "model").glob("*.py"))]

    input_files = {
        "train.csv", "test_clean.csv", "config/final_model.json",
        "cache/minilm_74ac9e973bcd0e15.npy", "cache/mpnet_74ac9e973bcd0e15.npy",
        "cache/specter2_cache.zip", "cache/specter2_regression_cache.zip",
        "results/run_manifest.json", "results/fold_manifest.json",
        "runs/specter2_preparation/model_lock.json",
        "runs/specter2_regression_preparation/model_lock.json",
        config["submission"], config["snapshot_submission"], config["public_evidence"],
    }
    input_files.update(config["evidence_sha256"])
    for folder in [config["source_run"], config["secondary_run"]]:
        input_files.update(
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / folder).iterdir()
            if path.is_file() and path.suffix in {".json", ".csv"}
        )
    for name in ["fold_scores.csv", "oof.csv", "submission_candidate.csv"]:
        input_files.add(f"{config['saved_replay']}/{name}")
    input_files = sorted(input_files)
    for name in source_files + input_files:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(name)

    # ZIP nhúng giữ nguyên bytes, kể cả CRLF của source gốc được khóa hash.
    source_buffer = io.BytesIO()
    with zipfile.ZipFile(source_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in source_files:
            archive.writestr(name, (ROOT / name).read_bytes())
    encoded_source = base64.b64encode(source_buffer.getvalue()).decode("ascii")

    cells = [markdown("""# CO3029 — chạy model cuối trên Google Colab

Notebook chứa code model đang dùng trong repo: tiền xử lý tiêu đề, nạp embedding, Ridge/SVR, đánh giá theo folds đã lưu và xuất CSV dự đoán. Dùng **CPU**, không cần GPU hoặc chạy lại encoder.

## Cách dùng

1. Mở notebook này bằng Colab (File → Upload notebook).
2. Chọn Run all; khi được hỏi, upload `final_model_inputs.zip` đi kèm. Hoặc đặt ZIP trên Drive và điền đường dẫn ở bước 3.
3. Tải `submission.csv` và gói kết quả ở cuối notebook. Để chạy lại evaluation, bật `RUN_REPLAY` ở bước 6.

ZIP đi kèm chứa train/test, bốn cache và bằng chứng/config đã chốt. Không chứa API key, `.secrets/`, môi trường ảo hoặc dữ liệu mới thu thập. Các bước setup cần Internet để cài Python/thư viện; không tải model pretrained.

Đây là **refit/replay model đã chốt**, không tìm tham số hay tái chạy toàn bộ thử nghiệm lịch sử. Các bộ fold và rule đã lưu được dùng lại; không chia lại fold hoặc truy vấn abstract. Bộ test integration đầy đủ của repo không được đóng gói.

Public **0.67610** do người dùng báo bằng ảnh; không thể tính lại Public từ dữ liệu local. Khác nền tảng Windows/Linux có thể gây sai lệch số học: predict cho phép sai số tuyệt đối <=1e-10 khi đúng ID, chọn/bỏ và thứ tự đọc; hash thực tế vẫn được ghi và không thay bản chốt. Replay vẫn kiểm tra khớp bytes.
"""), markdown("## 1. Khởi tạo thư mục chạy và hàm gọi lệnh"), code('''
        import base64
        from datetime import datetime, timezone
        import io
        import json
        import os
        from pathlib import Path
        import subprocess
        import sys
        import zipfile

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        WORK = Path("/content") / f"co3029_final_{stamp}"
        WORK.mkdir(parents=True, exist_ok=False)
        os.chdir(WORK)
        output_folders = []

        def run_command(arguments):
            arguments = [str(value) for value in arguments]
            print("RUN:", " ".join(arguments), flush=True)
            completed = subprocess.run(
                arguments, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            # Colab có thể không hiển thị output khi subprocess kế thừa stdout.
            # Đọc rồi in qua kernel để giữ nguyên nguyên nhân lỗi trong cell.
            if completed.stdout:
                print(completed.stdout, end="", flush=True)
            completed.check_returncode()
            return completed

        def extract_checked(archive, allowed_names):
            if len(archive.namelist()) != len(allowed_names) or set(archive.namelist()) != set(allowed_names):
                raise ValueError("ZIP không đúng danh sách file của bản đóng gói này.")
            for name in allowed_names:
                if not (WORK / name).resolve().is_relative_to(WORK.resolve()):
                    raise ValueError("Đường dẫn ZIP không hợp lệ.")
            archive.extractall(WORK)

        print("Thư mục chạy:", WORK)
    '''), markdown("## 2. Khôi phục code và cài môi trường riêng\n\nCode được nhúng trong ZIP nhỏ để giữ nguyên bytes của các module gốc. Có thể xem các file sau giải nén ở thanh Files của Colab."), code(
        '# @title Khôi phục source code đã đóng gói\n'
        f'SOURCE_ZIP_BASE64 = {encoded_source!r}\n'
        f'SOURCE_FILES = {source_files!r}\n'
        'with zipfile.ZipFile(io.BytesIO(base64.b64decode(SOURCE_ZIP_BASE64))) as archive:\n'
        '    extract_checked(archive, SOURCE_FILES)\n'
        'print("Đã khôi phục", len(SOURCE_FILES), "file code.")\n',
        {"cellView": "form"}), code('''
        # Không thay phiên bản numpy/sklearn của kernel Colab đang mở.
        # Chạy model trong Python 3.12.10 riêng, cài đúng requirements gốc.
        ENVIRONMENT = Path("/content/co3029_python312")
        PYTHON = ENVIRONMENT / "bin/python"
        run_command([sys.executable, "-m", "pip", "install", "--quiet", "uv"])
        if not PYTHON.exists():
            run_command([sys.executable, "-m", "uv", "venv", "--python", "3.12.10", ENVIRONMENT])
        run_command([sys.executable, "-m", "uv", "pip", "install", "--python", PYTHON,
                     "-r", WORK / "requirements.txt"])
        run_command([PYTHON, "--version"])
    '''), markdown("## 3. Nạp ZIP đầu vào\n\nĐể trống `INPUT_ZIP_ON_DRIVE` thì notebook hỏi upload. Nếu dùng Drive, nhập đường dẫn đầy đủ, ví dụ `/content/drive/MyDrive/CO3029/final_model_inputs.zip`. Chỉ dùng đúng ZIP đi kèm notebook."), code(
        'INPUT_ZIP_ON_DRIVE = ""\n'
        f'INPUT_FILES = {input_files!r}\n'
        'if INPUT_ZIP_ON_DRIVE:\n'
        '    from google.colab import drive\n'
        '    drive.mount("/content/drive")\n'
        '    input_zip = Path(INPUT_ZIP_ON_DRIVE)\n'
        'else:\n'
        '    from google.colab import files\n'
        '    uploaded = files.upload()\n'
        '    if "final_model_inputs.zip" not in uploaded:\n'
        '        raise ValueError("Hãy upload file final_model_inputs.zip đi kèm.")\n'
        '    input_zip = WORK / "final_model_inputs.zip"\n'
        '    del uploaded\n'
        'with zipfile.ZipFile(input_zip) as archive:\n'
        '    extract_checked(archive, INPUT_FILES)\n'
        'print("Đã nạp", len(INPUT_FILES), "file dữ liệu/cache/bằng chứng.")\n'
    ), markdown("## 4. Kiểm tra đầu vào và kết quả đã lưu\n\nVerify kiểm tra hash, thứ tự ID, Q/R/S từ OOF, nhóm tiêu đề và replay đã lưu; bước này chưa huấn luyện lại."), code('''
        run_command([PYTHON, "run_model.py", "verify"])
    '''), markdown("## 5. Fit toàn train và xuất CSV dự đoán test\n\nGiữ rule cuối: `title_only:6`, C=3, epsilon=0.01, bonus=0.5; trộn 0.5 baseline + 0.5 SPECTER2, ngưỡng -0.3. Có 596 bài test; CSV mong đợi có 336 priority dương và 260 bằng 0."), code('''
        prediction_folder = Path("runs") / f"colab_refit_{datetime.now(timezone.utc).strftime('%H%M%S_%f')}"
        output_folders.append(prediction_folder)
        run_command([PYTHON, "run_model.py", "predict", "--out", prediction_folder,
                     "--allow-numerical-match"])
        print(json.dumps(json.loads((prediction_folder / "verification.json").read_text(encoding="utf-8")),
                         indent=2, ensure_ascii=False))
        from google.colab import files
        files.download(str(prediction_folder / "submission.csv"))
    '''), markdown("## 6. Tùy chọn: đánh giá lại bằng các fold/rule đã lưu\n\nĐặt `RUN_REPLAY=True` để fit lại 5 outer folds. `SEED=20261111` dùng seed chính; đổi thành `20261113` để kiểm tra seed phụ. Không search lại inner CV. Điểm development CV S đã lưu là 0.6537722484 và 0.6522262989; không gọi là untouched holdout."), code('''
        RUN_REPLAY = False
        SEED = 20261111
        if RUN_REPLAY:
            replay_folder = Path("runs") / f"colab_replay_{SEED}_{datetime.now(timezone.utc).strftime('%H%M%S_%f')}"
            output_folders.append(replay_folder)
            run_command([PYTHON, "run_model.py", "replay", "--seed", str(SEED), "--out", replay_folder])
            print((replay_folder / "comparison.csv").read_text(encoding="utf-8"))
        else:
            print("Bỏ qua replay. Bật RUN_REPLAY nếu cần chạy lại evaluation.")
    '''), markdown("## 7. Tải toàn bộ kết quả vừa chạy\n\nGói kết quả chỉ chứa output mới, không kèm lại cache. Nếu predict/replay báo lệch bytes, có thể chạy riêng cell này để lấy file chẩn đoán; không coi đó là tái lập thành công."), code('''
        result_zip = WORK / "co3029_final_outputs.zip"
        with zipfile.ZipFile(result_zip, "w", zipfile.ZIP_DEFLATED) as archive:
            for folder in output_folders:
                if folder.exists():
                    for path in sorted(folder.rglob("*")):
                        if path.is_file():
                            archive.write(path, path.as_posix())
        from google.colab import files
        files.download(str(result_zip))
    '''), markdown("""## Xem code và phạm vi đóng gói

Mở Files → thư mục chạy `co3029_final_*` → `model/pipeline.py`, `model/data.py`, `model/evaluation.py`, `model/workflows.py`. Để hiểu từng bước, đọc tài liệu trong repo; notebook gọi đúng các file source này qua `run_model.py`.

Gói chỉ mang code và bằng chứng cần cho verify/predict/replay; không mang toàn bộ archive, script search cũ hay bộ test integration. Cache là các file đã có, không được encode lại. Chỉ dùng nhãn train; không có nhãn test ẩn.

Setup môi trường tham khảo [uv: Python environments](https://docs.astral.sh/uv/pip/environments/). Colab có thể thay đổi Python/thư viện nền theo [Runtime Version FAQ](https://research.google.com/colaboratory/runtime-version-faq.html), nên notebook dùng môi trường riêng.

Đã có kiểm chứng local của gói giải nén; chưa chạy trực tiếp trên Colab/Linux khi tạo notebook. Việc cài Python/package cần mạng và phụ thuộc runtime Colab.
""")]

    INPUTS.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(INPUTS, "x", zipfile.ZIP_DEFLATED) as archive:
        for name in input_files:
            # Copy file hiện có vào gói; không ghi lại hay sinh thêm cache.
            archive.write(ROOT / name, name)
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "colab": {"name": NOTEBOOK.name, "provenance": []},
        },
        "cells": cells,
    }
    for index, cell in enumerate(cells):
        cell["id"] = f"final-model-{index:02d}"
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"notebook": str(NOTEBOOK), "input_zip": str(INPUTS),
                      "input_files": len(input_files), "source_files": len(source_files),
                      "input_zip_MiB": round(INPUTS.stat().st_size / 1024**2, 2)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-source", action="store_true", help="Chỉ cập nhật code nhúng.")
    args = parser.parse_args()
    if args.refresh_source:
        refresh_source()
    else:
        build()
