"""Điểm chạy chung. Đọc model/pipeline.py để hiểu thuật toán model."""
import argparse
import json
import sys
import unittest

from model.workflows import PRIMARY_SEED, SECONDARY_SEED, predict, replay
from scripts.validation import common
from scripts.validation.report_assets import report_assets
from scripts.validation.verify import verify


def run_tests():
    """Chạy toàn bộ bộ kiểm thử trong thư mục tests/ trên một luồng."""
    from threadpoolctl import threadpool_limits

    suite = unittest.defaultTestLoader.discover(
        str(common.ROOT / "tests"),
        pattern="test_*.py",
    )
    with threadpool_limits(limits=1):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    return {"tests_passed": result.testsRun}


def read_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Kiểm tra dữ liệu và kết quả đã lưu; không train.")
    commands.add_parser("test", help="Kiểm thử pipeline và so sánh code mới với code gốc.")
    commands.add_parser("prepare-baseline", help="Tạo cache baseline nếu thiếu; cần mạng.")
    for name in ["predict", "replay", "report-assets"]:
        command = commands.add_parser(name)
        command.add_argument("--out", required=True, help="Thư mục MỚI trong runs/.")
        if name == "predict":
            command.add_argument(
                "--allow-numerical-match",
                action="store_true",
                help="Chấp nhận sai số <=1e-10 nếu giữ nguyên chọn/bỏ và thứ tự đọc.",
            )
        if name == "replay":
            command.add_argument(
                "--seed",
                type=int,
                choices=[PRIMARY_SEED, SECONDARY_SEED],
                default=PRIMARY_SEED,
            )
    return parser.parse_args()


def main():
    # Windows có thể mặc định cp1252; dùng UTF-8 để in tiếng Việt.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    # Mọi đường dẫn dữ liệu được hiểu tính từ gốc project.
    common.setup()
    args = read_arguments()

    if args.command == "predict":
        result = predict(args.out, allow_numerical_match=args.allow_numerical_match)
    elif args.command == "replay":
        result = replay(args.out, args.seed)
    elif args.command == "verify":
        result = verify()
    elif args.command == "report-assets":
        result = report_assets(args.out)
    elif args.command == "test":
        result = run_tests()
    else:
        from scripts.preparation.prepare_embeddings import run
        run("train.csv", "test_clean.csv", "cache")
        result = {"cache": "cache", "next": "run_model.py verify"}

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
