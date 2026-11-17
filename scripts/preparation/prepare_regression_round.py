"""Controlled next GPU round: change only the SPECTER2 task adapter."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen


def run():
    source=Path('runs/specter2_preparation');out=Path('runs/specter2_regression_preparation')
    out.mkdir(parents=True,exist_ok=True)
    lockpath=out/'model_lock.json'
    if not lockpath.exists():
        lock=json.loads((source/'model_lock.json').read_text())
        repo='allenai/specter2_regression'
        with urlopen('https://huggingface.co/api/models/'+repo,timeout=30) as response:
            revision=json.load(response)['sha']
        lock['adapter']=dict(repo=repo,revision=revision)
        lockpath.write_text(json.dumps(lock,indent=2))
    for name in ['papers.csv','abstract_manifest.json']:
        shutil.copyfile(source/name,out/name)
    names=['papers.csv','abstract_manifest.json','model_lock.json']
    bundle=dict(schema=1,sha256={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in names})
    (out/'bundle_manifest.json').write_text(json.dumps(bundle,indent=2))
    Path('colab_inputs').mkdir(exist_ok=True)
    with zipfile.ZipFile('colab_inputs/specter2_regression_input.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in names+['bundle_manifest.json']:z.write(out/name,name)
    nb=json.loads(Path('notebooks/SPECTER2_Colab.ipynb').read_text(encoding='utf-8'))
    for cell in nb['cells']:
        text=''.join(cell['source']).replace('specter2_colab_input.zip','specter2_regression_input.zip').replace('specter2_cache.zip','specter2_regression_cache.zip')
        if cell['cell_type']=='markdown':
            text=text.replace('proximity adapter','regression adapter').replace('runs/specter2_round1','runs/specter2_regression_round4 --model-lock runs/specter2_regression_preparation/model_lock.json')
            text=text.replace('https://huggingface.co/allenai/specter2)', 'https://huggingface.co/allenai/specter2_regression)')
        else:compile(text,'<regression notebook cell>','exec')
        cell['source']=text.splitlines(True)
    nb['cells'][0]['source'].insert(0,'# Đợt 2 — adapter cho regression\nGiữ nguyên văn bản, CLS pooling và hai nhánh để đo riêng tác động của adapter.\n\n')
    nb['metadata']['colab']['name']='SPECTER2_Regression_Colab.ipynb'
    Path('notebooks/SPECTER2_Regression_Colab.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf-8')
    (out/'design.json').write_text(json.dumps(dict(hypothesis='Regression-specific scientific representation may suit downstream preference regression better than proximity adapter.',
        controlled='Same 3090 records, abstracts, base encoder, CLS pooling, max_length, fold protocol and model grids.',
        source='https://huggingface.co/allenai/specter2_regression',status='prepared_not_evaluated'),indent=2))
    print(lockpath.read_text());print('Prepared regression notebook and input ZIP.')


if __name__=='__main__':run()
