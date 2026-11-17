"""Merge verified additions while preserving original abstracts."""
import csv
import argparse
import json
from pathlib import Path
from prepare_specter_inputs import clean,title_key,sha


def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def run(sources=None, output='runs/expanded_text_preparation'):
    base=Path('runs/specter2_preparation');out=Path(output)
    out.mkdir(exist_ok=True)
    if (out/'abstract_manifest.json').exists():raise ValueError('Completed snapshot exists.')
    original=read(base/'papers.csv');expected={(r['split'],r['id']) for r in original}
    meta={(split,r['id']):r for split,name in [('train','train.csv'),('test','test_clean.csv')] for r in read(name)}
    assert expected==set(meta)
    additions={};inputs={}
    for name in sources or ['runs/openalex_expansion','runs/abstract_expansion']:
        path=Path(name)/'papers.csv';rows=read(path)
        manifest=json.loads(path.with_name('abstract_manifest.json').read_text())
        assert sha(path)==manifest['papers_sha256']
        assert all(sha(fn)==digest for fn,digest in manifest['input_sha256'].items())
        assert len(rows)==len(expected) and {(r['split'],r['id']) for r in rows}==expected
        inputs[str(path)]=sha(path)
        for r in rows:
            key=(r['split'],r['id']);m=meta[key]
            assert clean(r['title'])==clean(m['title'])
            if not r['abstract']:continue
            assert title_key(r['matched_title'])==title_key(m['title'])
            assert abs(int(r['matched_year'])-int(m['year']))<=1
            assert r['source'] in ['OpenAlex','Semantic Scholar'] and r['source_url'].startswith('https://')
            additions.setdefault(key,r)
    final=[];added=[]
    for r in original:
        key=(r['split'],r['id'])
        if not r['abstract'] and key in additions:
            final.append(additions[key]);added.append(additions[key])
        else:final.append(r)
    for filename,rows in [('papers.csv',final),('added_abstracts.csv',added)]:
        with (out/filename).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=original[0].keys());writer.writeheader();writer.writerows(rows)
    report=dict(input_sha256=json.loads((base/'abstract_manifest.json').read_text())['input_sha256'],
        papers_sha256=sha(out/'papers.csv'),parent_papers_sha256=sha(base/'papers.csv'),
        added=len(added),abstract_count=sum(bool(r['abstract']) for r in final),total=len(final),
        source_inputs=inputs,coverage={split:dict(total=sum(r['split']==split for r in final),
            with_abstract=sum(r['split']==split and bool(r['abstract']) for r in final)) for split in ['train','test']},
        matching='Exact normalized title and publication year difference <= 1; identifiers used where available.',
        preserved_original_abstracts=True,missing_policy='Title-only fallback',
        sources=['https://help.openalex.org/api/','https://api.semanticscholar.org/api-docs/graph'],
        test_metadata_use='Public text lookup only; no test labels, memberships or fitted test statistics.')
    (out/'abstract_manifest.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--sources',nargs='+')
    parser.add_argument('--out',default='runs/expanded_text_preparation')
    args=parser.parse_args()
    run(args.sources,args.out)
