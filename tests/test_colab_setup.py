"""Check the generated setup cell, including useful subprocess failure output."""
import ast
import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path


class SetupTests(unittest.TestCase):
    def test_generated_setup_logging(self):
        nb = json.loads(Path('notebooks/SPECTER2_Colab.ipynb').read_text(encoding='utf-8'))
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), '<cell>', 'exec')
        src = ''.join(nb['cells'][1]['source'])
        self.assertIn('specter2_env_v2', src)
        self.assertNotIn("'-m', 'venv'", src)
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef))
        namespace = {'subprocess': subprocess}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<setup>', 'exec'), namespace)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            namespace['run_setup']([sys.executable, '-c', "print('setup-ok')"])
            with self.assertRaisesRegex(RuntimeError, 'exit 2'):
                namespace['run_setup']([sys.executable, '-c', "import sys; print('actual-error', file=sys.stderr); sys.exit(2)"])
        self.assertIn('setup-ok', output.getvalue())
        self.assertIn('actual-error', output.getvalue())


if __name__ == '__main__': unittest.main()
