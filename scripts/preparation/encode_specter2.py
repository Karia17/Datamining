"""Frozen SPECTER2 proximity embeddings, resumable shards with record identities."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import shutil
from pathlib import Path

os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
import numpy as np
import torch
from adapters import AutoAdapterModel
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(papers, lock_path, out, device, limit=0):
    lock = json.loads(Path(lock_path).read_text())
    rows = list(csv.DictReader(open(papers, encoding='utf-8', newline='')))
    assert len({(r['split'], r['id']) for r in rows}) == len(rows)
    if limit:
        rows = rows[:limit]
    assert device != 'cuda' or torch.cuda.is_available(), 'Select a GPU runtime in Colab.'
    torch.manual_seed(20261113)
    torch.set_num_threads(4)
    if device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    config = dict(schema=1, encoder_sha256=sha(__file__), papers_sha256=sha(papers), lock=lock, rows=len(rows),
        pooling='CLS', max_length=512, dtype='float32', normalization='none',
        batch_size=8, chunk_size=128, device=device,
        hardware=torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU',
        packages={n: importlib.metadata.version(n) for n in ['torch','adapters','transformers','numpy','huggingface-hub','tokenizers']})
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    root = Path(out) / fingerprint[:16]; root.mkdir(parents=True, exist_ok=True)
    (root / 'encoding_config.json').write_text(json.dumps(config, indent=2))
    shutil.copyfile(papers, root / 'papers.csv')
    paths = {}
    for key in ['base', 'adapter']:
        item = lock[key]
        paths[key] = snapshot_download(item['repo'], revision=item['revision'],
            allow_patterns=['*.json', '*.bin', '*.safetensors', 'vocab.txt'])
    tok = AutoTokenizer.from_pretrained(paths['base'])
    model = AutoAdapterModel.from_pretrained(paths['base'], attn_implementation='eager')
    model.load_adapter(paths['adapter'], load_as='specter2', set_active=True)
    assert model.active_adapters is not None and 'specter2' in model.active_adapters.flatten()
    print('Active adapters:', model.active_adapters, flush=True)
    model.to(device).eval()
    shards = []
    for variant in ['title_only', 'title_abstract']:
        for start in range(0, len(rows), config['chunk_size']):
            part = rows[start:start+config['chunk_size']]
            name = f'{variant}_{start:05d}.npz'; path = root / name
            ids = np.array([r['id'] for r in part]); splits = np.array([r['split'] for r in part])
            checksum = path.with_suffix('.sha256')
            if path.exists() and checksum.exists():
                assert sha(path) == checksum.read_text(), 'Corrupted checkpoint shard.'
                with np.load(path, allow_pickle=False) as saved:
                    assert np.array_equal(saved['ids'], ids) and np.array_equal(saved['splits'], splits)
                    assert saved['embeddings'].shape == (len(part), 768) and np.isfinite(saved['embeddings']).all()
            else:
                embeddings = []
                for offset in range(0, len(part), config['batch_size']):
                    batch = part[offset:offset+config['batch_size']]
                    # Identical separator convention in both arms; missing abstract falls back exactly.
                    texts = [r['title'] + tok.sep_token + (r['abstract'] if variant == 'title_abstract' else '') for r in batch]
                    inputs = tok(texts, padding=True, truncation=True, max_length=512,
                                 return_tensors='pt', return_token_type_ids=False).to(device)
                    with torch.inference_mode():
                        e = model(**inputs).last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
                    assert e.shape == (len(batch), 768) and np.isfinite(e).all()
                    embeddings.append(e)
                temporary = path.with_suffix('.tmp')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream, ids=ids, splits=splits, embeddings=np.vstack(embeddings))
                temporary.replace(path)
                checksum.write_text(sha(path))
            shards.append(dict(file=name, variant=variant, start=start, rows=len(part), sha256=sha(path)))
            print(variant, min(start+len(part), len(rows)), '/', len(rows), flush=True)
    manifest = dict(config=config, fingerprint=fingerprint, shards=shards,
                    complete=(limit == 0), test_metadata_use='Encode public bibliographic text independently; no fitting, labels or membership.')
    (root / 'cache_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('CACHE_DIRECTORY', root, flush=True)
    return root


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--papers', required=True); p.add_argument('--lock', required=True)
    p.add_argument('--out', required=True); p.add_argument('--device', default='cuda', choices=['cuda','cpu'])
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); encode(a.papers, a.lock, a.out, a.device, a.limit)
