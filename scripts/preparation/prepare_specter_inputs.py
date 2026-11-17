"""Fetch public bibliographic abstracts, conservatively verify matches, save provenance.

No labels are sent to providers. Raw responses are cached for offline auditing.
Only OpenAlex public metadata is used. An optional local key is sent in a header,
never in URLs, saved responses, logs, or Colab bundles.
"""
import argparse
import csv
import hashlib
import html
import json
import os
import re
import time
import unicodedata
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from urllib.error import HTTPError

REQUEST_LOCK = threading.Lock()
LAST_REQUEST = 0.0
API_KEY = ''
MIN_INTERVAL = 3.2


def redact(value):
    text = str(value)
    return text.replace(API_KEY, '[REDACTED]') if API_KEY else text


def error_detail(error):
    return getattr(error, 'safe_detail', redact(error))


def load_api_key(path='.secrets/openalex_api_key.txt'):
    key=os.environ.get('OPENALEX_API_KEY','').strip()
    if not key and Path(path).exists():
        key=Path(path).read_text(encoding='utf-8-sig').strip()
    if key and (not key.isascii() or any(c.isspace() for c in key)):
        raise ValueError('API key must be one ASCII token without whitespace; its value is not logged.')
    return key


def request_headers(url):
    headers={'User-Agent':'CO3029-academic-metadata/1.0'}
    if API_KEY:
        if urlsplit(url).scheme!='https' or urlsplit(url).netloc!='api.openalex.org':
            raise ValueError('Refusing to send credentials outside the OpenAlex API.')
        headers['Authorization']='Bearer '+API_KEY
    return headers


def check_access():
    global API_KEY
    API_KEY=load_api_key()
    if not API_KEY:raise ValueError('No local key saved.')
    url='https://api.openalex.org/rate-limit'
    try:
        with urlopen(Request(url,headers=request_headers(url)),timeout=30) as response:
            status=response.status;body=json.load(response);retry=response.headers.get('Retry-After')
    except HTTPError as error:
        status=error.code;body=json.loads(error.read());retry=error.headers.get('Retry-After')
    def safe(value):
        if isinstance(value,dict):
            return {k:safe(v) for k,v in value.items() if not any(s in k.lower() for s in ['key','email','name'])}
        if isinstance(value,list):return [safe(v) for v in value]
        if isinstance(value,str):return value.replace(API_KEY,'[REDACTED]')
        return value
    report=dict(status=status,retry_after=retry,response=safe(body))
    Path('runs/openalex_access.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


def clean(text):
    return ' '.join(unicodedata.normalize('NFKC', html.unescape(str(text))).split())


def title_key(text):
    return re.sub(r'[^\w\s]', '', clean(text).casefold()).strip()


def doi_key(text):
    text = re.sub(r'^(https?://(dx\.)?doi.org/|doi:)', '', text.strip(), flags=re.I)
    return text.casefold() if re.match(r'^10\.\d{4,9}/\S+$', text, re.I) else ''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def request_json(url, cache):
    global LAST_REQUEST
    path = cache / (hashlib.sha256(url.encode()).hexdigest() + '.json')
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))['response']
    for attempt in range(3):
        try:
            with REQUEST_LOCK:
                time.sleep(max(0, MIN_INTERVAL - (time.monotonic()-LAST_REQUEST)))
                LAST_REQUEST = time.monotonic()
            req = Request(url, headers=request_headers(url))
            with urlopen(req, timeout=30) as response:
                data = json.load(response)
            path.write_text(json.dumps({'url': url, 'retrieved_utc': datetime.now(timezone.utc).isoformat(),
                                        'response': data}, ensure_ascii=False), encoding='utf-8')
            time.sleep(.15)
            return data
        except HTTPError as e:
            body = e.read().decode('utf-8', errors='replace')
            retry = e.headers.get('Retry-After')
            e.safe_detail = redact(f'HTTP {e.code}; Retry-After={retry}; {body}')[:2000]
            (cache / (path.stem + '.error.json')).write_text(json.dumps(dict(
                status=e.code, retry_after=retry, detail=e.safe_detail,
                retrieved_utc=datetime.now(timezone.utc).isoformat()), indent=2), encoding='utf-8')
            if e.code == 429:
                # Resume later; do not blindly retry a paced or exhausted account.
                raise
            if e.code not in [429, 500, 502, 503, 504] or attempt == 2:
                raise
            time.sleep(min(30, 3 * 2 ** attempt))


def abstract_text(work):
    inverted = work.get('abstract_inverted_index') or {}
    pairs = sorted((pos, word) for word, positions in inverted.items() for pos in positions)
    return clean(' '.join(word for _, word in pairs))


def verified(record, work):
    # Exact normalized title is compulsory even for DOI hits: supplied identifiers can be wrong.
    if title_key(record['title']) != title_key(work.get('title') or ''):
        return False
    year = work.get('publication_year')
    return year is not None and abs(int(record['year']) - int(year)) <= 1


def run(max_search, out_dir='runs/openalex_expansion', cache_dir='runs/specter2_preparation/openalex_responses', require_key=False,
        max_new_searches=150, request_interval=3.2, workers=1):
    global API_KEY, MIN_INTERVAL
    API_KEY=load_api_key()
    if max_new_searches < 0 or request_interval < 0 or workers < 1:
        raise ValueError('Invalid request limits.')
    MIN_INTERVAL = request_interval
    if require_key and not API_KEY:
        raise ValueError('Save the key in .secrets/openalex_api_key.txt; do not paste it into chat.')
    print('Authenticated OpenAlex requests:',bool(API_KEY),flush=True)
    out = Path(out_dir)
    if (out/'abstract_manifest.json').exists():
        raise ValueError('Use a new --out directory to preserve prior evidence.')
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(cache_dir); raw.mkdir(parents=True,exist_ok=True)
    expected = json.loads(Path('results/run_manifest.json').read_text())['input_sha256']
    assert all(sha(p) == h for p, h in expected.items())
    records = []
    for split, filename in [('train', 'train.csv'), ('test', 'test_clean.csv')]:
        with open(filename, encoding='utf-8-sig', newline='') as stream:
            records.extend({**{k: v for k, v in r.items() if k != 'Label'}, 'split': split} for r in csv.DictReader(stream))
    works_by_doi = {}
    dois = sorted({doi_key(r['doi']) for r in records} - {''})
    failures = []
    for i in range(0, len(dois), 40):
        url = 'https://api.openalex.org/works?' + urlencode({'filter': 'doi:' + '|'.join(dois[i:i+40]), 'per_page': 100})
        try:
            data = request_json(url, raw)
            for w in data['results']:
                works_by_doi[doi_key(w.get('doi') or '')] = w
        except Exception as e:
            failures.append({'phase': 'doi_batch', 'offset': i, 'error': error_detail(e)})
            # Stop immediately on network/access errors; allow a resumable rerun.
            (out / 'fetch_errors.json').write_text(json.dumps(failures, indent=2))
            raise
        print('DOI batch', min(i+40, len(dois)), '/', len(dois), flush=True)
    # Bound new requests; hash ordering avoids always spending the budget on train first.
    pending = []
    for r in records:
        w = works_by_doi.get(doi_key(r['doi']))
        if not w or not verified(r, w) or not abstract_text(w):
            pending.append('https://api.openalex.org/works?' + urlencode({'search': clean(r['title']), 'per_page': 5}))
    urls = list(dict.fromkeys(pending[:max_search]))
    uncached = sorted((url for url in urls if not (raw / (hashlib.sha256(url.encode()).hexdigest()+'.json')).exists()),
                      key=lambda url: hashlib.sha256(url.encode()).hexdigest())
    deferred_urls = set(uncached[max_new_searches:])
    scheduled = [url for url in urls if url not in deferred_urls]
    failed_urls = set(deferred_urls)
    print('Uncached queries',len(uncached),'scheduled',min(len(uncached),max_new_searches),'deferred',len(deferred_urls),flush=True)
    unavailable = threading.Event()
    def lookup(url):
        cached = raw / (hashlib.sha256(url.encode()).hexdigest() + '.json')
        if unavailable.is_set() and not cached.exists():
            raise RuntimeError('Provider unavailable/rate budget exhausted; retained title fallback.')
        try:
            return request_json(url, raw)
        except HTTPError as e:
            if e.code in [401,402,403,429]: unavailable.set()
            raise
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(lookup, url): url for url in scheduled}
        for i, future in enumerate(as_completed(jobs)):
            try:
                future.result()
            except Exception as e:
                failed_urls.add(jobs[future])
                failures.append({'phase': 'title_prefetch', 'url': jobs[future], 'error': error_detail(e)})
            if i % 20 == 0:
                print('Title lookups (including cache)', i+1, '/', len(scheduled), 'errors', len(failures), flush=True)
                (out/'fetch_errors.json').write_text(json.dumps(failures,indent=2))
    found = {}; searches = 0
    for index, r in enumerate(records):
        w = works_by_doi.get(doi_key(r['doi']))
        match = 'doi_and_exact_title_year'
        if not w or not verified(r, w) or not abstract_text(w):
            w = None
            if searches < max_search:
                searches += 1
                url = 'https://api.openalex.org/works?' + urlencode({'search': clean(r['title']), 'per_page': 5})
                try:
                    if url in failed_urls:
                        raise RuntimeError('Lookup failed during prefetch; retained title-only fallback.')
                    candidates = request_json(url, raw)['results']
                    candidates = [c for c in candidates if verified(r, c) and abstract_text(c)]
                    # Refuse ambiguous distinct matches; no automatic fuzzy joins.
                    if len(candidates) == 1:
                        w = candidates[0]; match = 'exact_title_year'
                except Exception as e:
                    if url not in deferred_urls:
                        failures.append({'phase': 'title', 'split': r['split'], 'id': r['id'], 'error': error_detail(e)})
        if w and verified(r, w) and abstract_text(w):
            found[(r['split'], r['id'])] = dict(abstract=abstract_text(w), source='OpenAlex',
                source_url=w['id'], matched_title=w['title'], matched_doi=w.get('doi') or '',
                matched_year=w.get('publication_year'), match_method=match)
        if index % 100 == 0:
            print('Records', index, '/', len(records), 'abstracts', len(found), flush=True)
    fields = ['split', 'id', 'title', 'abstract', 'source', 'source_url', 'matched_title', 'matched_doi', 'matched_year', 'match_method']
    path = out / 'papers.csv'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for r in records:
            writer.writerow(dict(split=r['split'], id=r['id'], title=clean(r['title']),
                                 **found.get((r['split'], r['id']), {'match_method': 'title_only_fallback'})))
    report = dict(input_sha256=expected, papers_sha256=sha(path), total=len(records),
        abstract_count=len(found), coverage={split: {'total': sum(r['split']==split for r in records),
        'with_abstract': sum(k[0]==split for k in found)} for split in ['train', 'test']},
        title_searches=searches, deferred_title_queries=len(deferred_urls),max_new_searches=max_new_searches,
        request_interval=request_interval,workers=workers,
        failures=failures, source='https://api.openalex.org',authenticated=bool(API_KEY),
        matching='Exact normalized title and year difference <= 1; DOI checked when supplied. Ambiguous title hits rejected.',
        test_metadata_use='Public title/DOI/year used only to resolve bibliographic text; frozen encoder per record. No test labels or membership.',
        missing_policy='Use title alone; never generate abstracts.', retrieved_utc=datetime.now(timezone.utc).isoformat())
    (out / 'abstract_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k,v in report.items() if k != 'failures'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--max-search', type=int, default=4000)
    p.add_argument('--out',default='runs/openalex_expansion')
    p.add_argument('--response-cache',default='runs/specter2_preparation/openalex_responses')
    p.add_argument('--require-key',action='store_true')
    p.add_argument('--check-access',action='store_true')
    p.add_argument('--max-new-searches',type=int,default=150)
    p.add_argument('--request-interval',type=float,default=3.2)
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    if args.check_access:check_access()
    else:run(args.max_search,args.out,args.response_cache,args.require_key,args.max_new_searches,args.request_interval,args.workers)
