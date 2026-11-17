"""Điểm chạy chung. Đọc model/pipeline.py để hiểu thuật toán model."""
import argparse
import json
import sys
import unittest

from model.workflows import predict, replay
from scripts.validation import project_support as support


def run_tests():
    """Chạy mỗi test một lần, kể cả khi class bị import qua module khác."""
    from threadpoolctl import threadpool_limits

    test_folder = str(support.ROOT / "tests")
    discovered_tests = unittest.defaultTestLoader.discover(test_folder, pattern="test_*.py")
    unique_tests = {}

    def collect_tests(item):
        if isinstance(item, unittest.TestSuite):
            for child in item:
                collect_tests(child)
        else:
            unique_tests.setdefault(item.id(), item)

    collect_tests(discovered_tests)
    suite = unittest.TestSuite(unique_tests.values())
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
            command.add_argument("--allow-numerical-match", action="store_true",
                                 help="Chấp nhận sai số <=1e-10 nếu giữ nguyên chọn/bỏ và thứ tự đọc.")
        if name == "replay":
            command.add_argument("--seed", type=int, choices=[20261111, 20261113], default=20261111)
    return parser.parse_args()


def main():
    # Windows có thể mặc định cp1252; dùng UTF-8 để in tiếng Việt.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    # Mọi đường dẫn dữ liệu được hiểu tính từ gốc project.
    support.setup()
    args = read_arguments()

    if args.command == "predict":
        result = predict(args.out, allow_numerical_match=args.allow_numerical_match)
    elif args.command == "replay":
        result = replay(args.out, args.seed)
    elif args.command == "verify":
        result = support.verify()
    elif args.command == "report-assets":
        result = support.report_assets(args.out)
    elif args.command == "test":
        result = run_tests()
    else:
        from prepare_embeddings import run
        run("train.csv", "test_clean.csv", "cache")
        result = {"cache": "cache", "next": "run_model.py verify"}

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
