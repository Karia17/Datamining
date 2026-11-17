"""Package reviewed public text and immutable model revisions for Colab, without labels."""
import csv
import hashlib
import json
import zipfile
from pathlib import Path


def package():
    root=Path('runs/specter2_preparation')
    files=['papers.csv','abstract_manifest.json','model_lock.json']
    rows=list(csv.DictReader((root/'papers.csv').open(encoding='utf-8',newline='')))
    assert len(rows)==3090 and 'Label' not in rows[0]
    for split,name in [('train','train.csv'),('test','test_clean.csv')]:
        original=list(csv.DictReader(open(name,encoding='utf-8-sig',newline='')))
        assert [r['id'] for r in rows if r['split']==split] == [r['id'] for r in original]
    for r in rows:
        if r['abstract']:
            assert r['source']=='OpenAlex' and r['source_url'] and r['match_method']!='title_only_fallback'
    report=dict(schema=1,sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files})
    (root/'bundle_manifest.json').write_text(json.dumps(report,indent=2))
    Path('colab_inputs').mkdir(exist_ok=True)
    with zipfile.ZipFile('colab_inputs/specter2_colab_input.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in files+['bundle_manifest.json']: z.write(root/name,name)
    notebook=json.loads(Path('notebooks/SPECTER2_Colab.ipynb').read_text(encoding='utf-8'))
    for i,cell in enumerate(notebook['cells']):
        if cell['cell_type']=='code': compile(''.join(cell['source']),f'cell {i}','exec')
    print('Packaged specter2_colab_input.zip; 3090 records, no labels; all notebook cells compile.')


if __name__=='__main__': package()
