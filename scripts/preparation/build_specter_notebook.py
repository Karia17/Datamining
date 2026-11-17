"""Resolve immutable model revisions once and build a self-contained Colab notebook."""
import json
from pathlib import Path
from urllib.request import urlopen


def build():
    out = Path('runs/specter2_preparation'); out.mkdir(parents=True, exist_ok=True)
    lockfile = out / 'model_lock.json'
    if not lockfile.exists():
        lock = {}
        for key, repo in [('base','allenai/specter2_base'), ('adapter','allenai/specter2')]:
            with urlopen('https://huggingface.co/api/models/' + repo, timeout=30) as r:
                info = json.load(r)
            lock[key] = dict(repo=repo, revision=info['sha'])
        lockfile.write_text(json.dumps(lock, indent=2))
    cells = []
    def md(s): cells.append(dict(cell_type='markdown', metadata={}, source=s.splitlines(True)))
    def code(s):
        compile(s, '<notebook cell>', 'exec')
        cells.append(dict(cell_type='code', metadata={}, source=s.splitlines(True), outputs=[], execution_count=None))
    md('''# CO3029 — SPECTER2 title-only và title + abstract
Chọn **Runtime → Change runtime type → T4 GPU**, rồi **Run all**.
Upload `specter2_colab_input.zip` khi được hỏi. Cho phép mount Drive để lưu checkpoint.
Không cần train.csv/nhãn. Notebook chỉ tạo embedding đóng băng, không huấn luyện.

Hai nhánh dùng cùng base + proximity adapter, CLS pooling, tối đa 512 tokens, float32.
Abstract thiếu hoặc chưa xác minh: dùng title. Gói dữ liệu có nguồn và báo cáo tỷ lệ ghép.
Sau khi xong, tải `specter2_cache.zip` và đưa về thư mục dự án.
Nếu bị ngắt, mở lại notebook, upload cùng gói và Run all; các shard hoàn thành trên Drive được dùng lại.
Nguồn: [SPECTER2](https://huggingface.co/allenai/specter2),
[OpenAlex](https://help.openalex.org/api/),
[Knowledge Base](https://app.notion.com/p/404fdad73537815b88d2dca00f2eb1cf).
''')
    code('''import os, sys, subprocess
from pathlib import Path
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
# Colab's system Python may lack ensurepip. virtualenv seeds its own pip,
# without apt-get or the standard-library venv bootstrap.
def run_setup(command):
    print('Running:', ' '.join(map(str, command)), flush=True)
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(result.stdout, flush=True)
    if result.returncode:
        raise RuntimeError('Setup failed; full output is printed above (exit %s).' % result.returncode)

print('Colab Python:', sys.version, flush=True)
run_setup([sys.executable, '-m', 'pip', 'install', 'virtualenv==21.7.12'])
# A new path avoids the partially created environment from the old notebook.
ENV_DIR = '/content/specter2_env_v2'
run_setup([sys.executable, '-m', 'virtualenv', '--python', sys.executable,
           '--system-site-packages', '--no-periodic-update', ENV_DIR])
PY = ENV_DIR + '/bin/python'
run_setup([PY, '-m', 'pip', '--version'])
run_setup([PY, '-m', 'pip', 'install', 'adapters==1.2.0', 'transformers==4.51.3', 'numpy==2.3.5', 'huggingface-hub==0.34.4', 'tokenizers==0.21.4'])
run_setup([PY, '-c', "import torch; from adapters import AutoAdapterModel; from transformers import AutoTokenizer; assert torch.cuda.is_available(), 'Select GPU runtime'; assert tuple(map(int,torch.__version__.split('+')[0].split('.')[:2])) >= (2,6); print('Imports OK:', torch.__version__,torch.cuda.get_device_name(0))"])
''')
    code('''from google.colab import drive, files
import zipfile, json, hashlib
drive.mount('/content/drive')
uploaded = files.upload()
assert 'specter2_colab_input.zip' in uploaded
INPUT = Path('/content/specter2_input'); INPUT.mkdir(exist_ok=True)
allowed = {'papers.csv', 'abstract_manifest.json', 'model_lock.json', 'bundle_manifest.json'}
with zipfile.ZipFile('specter2_colab_input.zip') as z:
    assert set(z.namelist()) == allowed
    for name in allowed:
        (INPUT / name).write_bytes(z.read(name))
bundle = json.loads((INPUT / 'bundle_manifest.json').read_text())
for name, expected in bundle['sha256'].items():
    assert name in allowed
    assert hashlib.sha256((INPUT / name).read_bytes()).hexdigest() == expected, name
print(json.loads((INPUT / 'abstract_manifest.json').read_text())['coverage'])
''')
    code("Path('/content/encode_specter2.py').write_text(" + repr(Path('scripts/preparation/encode_specter2.py').read_text(encoding='utf-8')) + ", encoding='utf-8')\n")
    code('''CHECKPOINT = Path('/content/drive/MyDrive/CO3029_specter2_cache')
subprocess.run([PY, '-u', '/content/encode_specter2.py', '--papers', str(INPUT/'papers.csv'), '--lock', str(INPUT/'model_lock.json'), '--out', str(CHECKPOINT)], check=True)
''')
    code('''# Locate the complete cache for this exact input, then package only its declared files.
matches = []
for path in CHECKPOINT.glob('*/cache_manifest.json'):
    m = json.loads(path.read_text())
    if m['complete'] and m['config']['papers_sha256'] == bundle['sha256']['papers.csv'] and m['config']['lock'] == json.loads((INPUT/'model_lock.json').read_text()):
        matches.append(path)
assert matches
manifest_path = max(matches, key=lambda p: p.stat().st_mtime)
root = manifest_path.parent; m = json.loads(manifest_path.read_text())
with zipfile.ZipFile('/content/specter2_cache.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for name in ['cache_manifest.json', 'encoding_config.json', 'papers.csv'] + [s['file'] for s in m['shards']]:
        z.write(root/name, name)
    z.write(INPUT/'abstract_manifest.json', 'abstract_manifest.json')
    z.write(INPUT/'model_lock.json', 'model_lock.json')
files.download('/content/specter2_cache.zip')
''')
    md('''## Trở lại máy Windows
Đặt ZIP trong project, rồi chạy:
```powershell
.\\.venv\\Scripts\\python.exe evaluate_specter2.py --cache-zip specter2_cache.zip --out runs/specter2_round1
```
Script kiểm tra hash, ghép theo `(split,id)`, giữ nguyên outer folds và chọn tham số bằng inner CV.
Điểm CV là điểm phát triển; chỉ xuất ứng viên để xem, không tự nộp Kaggle.
''')
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator='GPU',
        kernelspec=dict(name='python3', display_name='Python 3'), colab=dict(name='SPECTER2_Colab.ipynb')), cells=cells)
    for i, cell in enumerate(cells): cell['id'] = f'specter2-{i}'
    Path('notebooks').mkdir(exist_ok=True)
    Path('notebooks/SPECTER2_Colab.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding='utf-8')
    print(lockfile.read_text()); print('Built SPECTER2_Colab.ipynb')


if __name__ == '__main__': build()
