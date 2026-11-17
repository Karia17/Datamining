"""Try public Semantic Scholar identifier lookups for missing abstracts only.

Never send labels. Require exact normalized title + year agreement and retain raw
responses. Stop on exhausted rate limits; preserve original input artifacts.
"""
import csv
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from prepare_specter_inputs import title_key,clean,doi_key,sha


def run():
    root=Path('runs/abstract_expansion');root.mkdir(exist_ok=True)
    raw=root/'semantic_scholar_responses';raw.mkdir(exist_ok=True)
    source=Path('runs/specter2_preparation')
    rows=list(csv.DictReader((source/'papers.csv').open(encoding='utf-8',newline='')))
    original={}
    for split,name in [('train','train.csv'),('test','test_clean.csv')]:
        for r in csv.DictReader(open(name,encoding='utf-8-sig',newline='')):original[(split,r['id'])]=r
    requested={}
    for r in rows:
        if r['abstract']:continue
        o=original[(r['split'],r['id'])];ident=o['doi']
        match=re.search(r'semanticscholar\.org/paper/(?:[^/]+/)?([0-9a-f]{40})$',ident,re.I)
        key=match.group(1) if match else ('DOI:'+doi_key(ident) if doi_key(ident) else '')
        if key:requested.setdefault(key,[]).append(r)
    ids=list(requested);added=0;errors=[];processed=0
    for start in range(0,len(ids),100):
        batch=ids[start:start+100];body=json.dumps({'ids':batch}).encode()
        path=raw/(hashlib.sha256(body).hexdigest()+'.json')
        if path.exists():data=json.loads(path.read_text(encoding='utf-8'))['response']
        else:
            data=None
            for attempt in range(2):
                try:
                    req=Request('https://api.semanticscholar.org/graph/v1/paper/batch?fields=title,abstract,year,externalIds,url',data=body,
                        headers={'Content-Type':'application/json','User-Agent':'CO3029-public-metadata/1.0'})
                    with urlopen(req,timeout=40) as response:data=json.load(response)
                    path.write_text(json.dumps(dict(ids=batch,retrieved_utc=datetime.now(timezone.utc).isoformat(),response=data),ensure_ascii=False),encoding='utf-8')
                    time.sleep(1.1);break
                except HTTPError as error:
                    if error.code==429 and attempt==0:
                        time.sleep(5);continue
                    errors.append(dict(offset=start,status=error.code,message=str(error)))
                    break
            if data is None:break
        assert len(data)==len(batch)
        for key,paper in zip(batch,data):
            processed+=1
            if not paper or not paper.get('abstract') or paper.get('year') is None:continue
            for r in requested[key]:
                o=original[(r['split'],r['id'])]
                if title_key(r['title'])!=title_key(paper.get('title') or ''):continue
                if abs(int(o['year'])-int(paper['year']))>1:continue
                r.update(abstract=clean(paper['abstract']),source='Semantic Scholar',source_url=paper['url'],
                    matched_title=paper['title'],matched_year=paper['year'],matched_doi=paper.get('externalIds',{}).get('DOI',''),
                    match_method='identifier_and_exact_title_year')
                added+=1
        print('Queried',processed,'/',len(ids),'added',added,flush=True)
    with (root/'papers.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    report=json.loads((source/'abstract_manifest.json').read_text())
    report.update(papers_sha256=sha(root/'papers.csv'),abstract_count=sum(bool(r['abstract']) for r in rows),
        coverage={split:dict(total=sum(r['split']==split for r in rows),with_abstract=sum(r['split']==split and bool(r['abstract']) for r in rows)) for split in ['train','test']},
        extra_source='https://api.semanticscholar.org/api-docs/graph',added=added,identifiers_queried=processed,
        extra_source_errors=errors,expanded_utc=datetime.now(timezone.utc).isoformat())
    (root/'abstract_manifest.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ['abstract_count','added','coverage','extra_source_errors']},indent=2))


if __name__=='__main__':run()
