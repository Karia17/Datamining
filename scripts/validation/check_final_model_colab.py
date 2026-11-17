"""Kiểm tra notebook đã đóng gói bằng môi trường local, không gọi Colab."""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import zipfile


ROOT = Path(__file__).resolve().parents[2]


def check(replay=False):
    notebook = json.loads((ROOT / "notebooks/FINAL_MODEL_Colab.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for index, source in enumerate(cells):
        compile(source, f"cell_{index}", "exec")

    initial_directory = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="co3029_colab_check_") as temporary:
        work = Path(temporary)
        namespace = {"WORK": work, "PYTHON": Path(sys.executable), "output_folders": []}
        # Giữ nguyên helper của notebook; chỉ bỏ bước tạo /content và cài môi trường.
        setup_nodes = [node for node in ast.parse(cells[0]).body
                       if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
        exec(compile(ast.Module(body=setup_nodes, type_ignores=[]), "notebook_setup", "exec"), namespace)

        downloads = []

        def upload():
            shutil.copyfile(ROOT / "handoff/colab/final_model_inputs.zip", work / "final_model_inputs.zip")
            return {"final_model_inputs.zip": b"local-upload-stub"}

        def download(filename):
            path = (work / filename).resolve()
            assert path.is_file()
            downloads.append(path)

        # Chỉ giả lập giao diện upload/download. Model, dữ liệu và CLI chạy thật.
        google = types.ModuleType("google")
        colab = types.ModuleType("google.colab")
        colab.files = types.SimpleNamespace(upload=upload, download=download)
        google.colab = colab
        previous = {name: sys.modules.get(name) for name in ["google", "google.colab"]}
        sys.modules.update({"google": google, "google.colab": colab})
        try:
            os.chdir(work)
            # Cell 1: source; cell 2: cài môi trường (bỏ qua ở local).
            exec(cells[1], namespace)
            for name in namespace["SOURCE_FILES"]:
                assert (work / name).read_bytes() == (ROOT / name).read_bytes(), name
            exec(cells[3], namespace)  # upload và giải nén
            for name in namespace["INPUT_FILES"]:
                assert (work / name).read_bytes() == (ROOT / name).read_bytes(), name
            exec(cells[4], namespace)  # verify
            exec(cells[5], namespace)  # fit và xuất CSV
            if replay:
                exec(cells[6].replace("RUN_REPLAY = False", "RUN_REPLAY = True"), namespace)
            else:
                exec(cells[6], namespace)
            exec(cells[7], namespace)  # đóng gói kết quả và download stub

            expected = json.loads((ROOT / "config/final_model.json").read_text(encoding="utf-8"))
            predicted = work / namespace["prediction_folder"] / "submission.csv"
            assert predicted.read_bytes() == (ROOT / expected["submission"]).read_bytes()
            with zipfile.ZipFile(work / "co3029_final_outputs.zip") as archive:
                assert not any(name.startswith("cache/") for name in archive.namelist())
                assert any(name.endswith("/submission.csv") for name in archive.namelist())
            assert len(downloads) == 2
        finally:
            os.chdir(initial_directory)
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
    print(json.dumps({"notebook_code_cells": len(cells), "all_bundled_bytes_match": True,
                      "local_verify_predict_download_passed": True,
                      "local_primary_replay_passed": replay,
                      "tested_on_real_colab": False}, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    check(parser.parse_args().replay)
