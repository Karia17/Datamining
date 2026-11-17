"""Công cụ kiểm tra bằng chứng và xuất bảng report.

Phần này phục vụ audit. Đọc model/pipeline.py để hiểu thuật toán model.
Các kiểm tra bản gốc vẫn giữ nguyên; code model mới được kiểm thử riêng.
"""
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path, PureWindowsPath


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'config/final_model.json'


def setup():
    """Thiết lập đường dẫn cho các công cụ kiểm chứng lịch sử."""
    os.chdir(ROOT)
    for folder in ['scripts/validation', 'scripts/history', 'scripts/experiments', 'scripts/preparation', 'tests']:
        sys.path.insert(0, str(ROOT / folder))
    sys.path.insert(0, str(ROOT))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fresh_output(value):
    path = Path(value).resolve()
    require(path.is_relative_to(ROOT / 'runs') and path != ROOT / 'runs', 'Output must be inside runs/.')
    require(not path.exists(), f'Use a new output directory: {path}')
    path.mkdir(parents=True)
    return path


def versions():
    expected = dict(line.strip().split('==') for line in (ROOT / 'requirements.txt').read_text().splitlines() if '==' in line)
    actual = {name: importlib.metadata.version(name) for name in expected}
    return {'expected': expected, 'actual': actual, 'match': actual == expected, 'python': platform.python_version()}


def verify():
    """Đối chiếu file/hash/OOF đã lưu; không huấn luyện hoặc đổi model."""
    import numpy as np
    import pandas as pd
    import optimize_ensemble as b
    from model.data import SPECTER_PROXIMITY_ZIP, SPECTER_REGRESSION_ZIP
    from scripts.validation.export_kaggle_candidate import audit_run
    cfg = read_json(CONFIG)
    source = Path(cfg['source_run'])
    manifest = read_json(source / 'run_manifest.json')
    design = read_json(source / 'design.json')
    checks = {}
    files = dict(manifest['input_sha256'])
    files.update({str(Path('cache') / k): v for k, v in manifest['baseline_embedding_sha256'].items()})
    files.update({SPECTER_PROXIMITY_ZIP: design['proximity_cache_sha256'],
                  SPECTER_REGRESSION_ZIP: design['regression_cache_sha256'],
                  cfg['submission']: cfg['submission_sha256'],
                  'results/fold_manifest.json': manifest['fold_manifest_sha256']})
    # Historical design records one absolute Windows source path. Match its
    # basename and bytes so checking the frozen source also works on a teammate's PC.
    files.update({PureWindowsPath(name).name: digest for name, digest in design['source_sha256'].items()})
    files.update(cfg['evidence_sha256'])
    for name, digest in files.items():
        require(Path(name).is_file(), f'Missing required artifact: {name}')
        checks[name] = sha(name) == digest
        require(checks[name], f'SHA-256 mismatch: {name}')
    train = pd.read_csv('train.csv', dtype=str, keep_default_na=False)
    test = pd.read_csv('test_clean.csv', dtype=str, keep_default_na=False)
    b.check_inputs(train, test)
    sub = pd.read_csv(cfg['submission'], dtype={'id': str})
    require(list(sub.columns) == ['id', 'priority'], 'Submission columns differ.')
    require(sub.id.tolist() == test.id.tolist() and sub.id.is_unique, 'Submission IDs differ.')
    require(np.isfinite(sub.priority).all() and sub.priority.ge(0).all(), 'Invalid priorities.')
    scores = {}
    groups = train.title.map(b.group_key).to_numpy()
    for name in [cfg['source_run'], cfg['secondary_run']]:
        _, score, folds = audit_run(name, train, test)
        for fold in folds:
            for split in [fold] + fold['inner']:
                require(not set(groups[split['fit']]) & set(groups[split['valid']]), 'Duplicate-title leakage.')
        scores[name] = score
    replay = Path(cfg['saved_replay'])
    replay_matches = {name: sha(source / name) == sha(replay / name)
                      for name in ['fold_scores.csv', 'oof.csv', 'submission_candidate.csv']}
    require(all(replay_matches.values()), 'Stored replay differs from selected run.')
    require(sha(source / 'submission_candidate.csv') == cfg['submission_sha256'], 'Selected CSV differs.')
    require(sha(cfg['snapshot_submission']) == cfg['submission_sha256'], 'Snapshot CSV differs.')
    return {'checks_passed': len(checks), 'source_run': cfg['source_run'], 'scores': scores,
            'rows': len(sub), 'positive': int(sub.priority.gt(0).sum()), 'zero': int(sub.priority.eq(0).sum()),
            'submission_sha256': cfg['submission_sha256'], 'saved_replay_matches': replay_matches,
            'environment': versions(), 'report_public_score': cfg['reported_public_score'],
            'public_evidence': 'User screenshot; remote file bytes not independently verified.'}






def report_assets(output):
    """Xuất bảng cho nhóm viết report từ OOF và dữ liệu đã có."""
    import numpy as np
    import pandas as pd
    import optimize_ensemble as b
    evidence = verify()
    out = fresh_output(output)
    cfg = read_json(CONFIG)
    train = pd.read_csv('train.csv', dtype={'id': str}, keep_default_na=False)
    test = pd.read_csv('test_clean.csv', dtype={'id': str}, keep_default_na=False)
    tables, folds, examples, groups = [], [], [], []
    paths = [cfg['source_run'], cfg['secondary_run']]
    for source in paths:
        p = Path(source)
        seed = read_json(p / 'run_manifest.json')['seed']
        score = pd.read_csv(p / 'fold_scores.csv')
        score.insert(0, 'seed', seed)
        folds.append(score)
        for family in ['baseline', 'inner_selected']:
            part = score[score.family == family]
            tables.append(dict(seed=seed, family=family, Q_mean=part.Q.mean(), R_mean=part.R.mean(),
                               S_mean=part.S.mean(), S_sd=part.S.std(ddof=1), source_run=source))
        if source != cfg['source_run']:
            continue
        oof = pd.read_csv(p / 'oof.csv', dtype={'id': str})
        frame = train.merge(oof[['id', 'fold', 'inner_selected', 'baseline']], on='id', validate='one_to_one')
        frame = frame.rename(columns={'inner_selected': 'priority', 'baseline': 'baseline_priority'})
        for fold, data in frame.groupby('fold'):
            fp = data[(data.Label == 1) & (data.priority > 0)].sort_values(['priority', 'id'], ascending=[False, True]).head(2)
            fn = data[(data.Label > 1) & (data.priority == 0)].sort_values(['Label', 'id'], ascending=[False, True]).head(2)
            for kind, case in [('selected_Label1', fp), ('excluded_worthwhile', fn)]:
                for row in case.to_dict('records'):
                    examples.append({'case': kind, **{k: row[k] for k in ['fold','id','title','venue','Label','priority','baseline_priority']}})
            for venue, sub in data.groupby('venue'):
                q, r, s = b.metric((sub.Label.to_numpy(float)-1)/4, sub.priority.to_numpy(), sub.id.to_numpy())
                groups.append(dict(fold=fold, venue=venue, n=len(sub), selected=int(sub.priority.gt(0).sum()), Q=q, R=r, S=s))
        pd.crosstab(frame.Label, frame.priority.gt(0).map({True: 'selected', False: 'excluded'})).to_csv(out / 'selection_by_label.csv')
    pd.DataFrame(tables).to_csv(out / 'local_comparison.csv', index=False)
    pd.concat(folds, ignore_index=True).to_csv(out / 'fold_scores.csv', index=False)
    pd.DataFrame(examples).to_csv(out / 'oof_error_examples.csv', index=False)
    pd.DataFrame(groups).to_csv(out / 'oof_venue_metrics.csv', index=False)
    train.Label.value_counts().sort_index().rename_axis('Label').reset_index(name='count').to_csv(out / 'label_distribution.csv', index=False)
    pd.concat([train.venue.value_counts().rename('train'), test.venue.value_counts().rename('test')], axis=1).fillna(0).astype(int).rename_axis('venue').to_csv(out / 'venue_distribution.csv')
    audit = []
    for name, frame in [('train', train), ('test', test)]:
        audit.append({'split': name, 'rows': len(frame), 'missing_authors': int(frame.authors.str.strip().eq('').sum()),
                      'missing_titles': int(frame.title.str.strip().eq('').sum()),
                      'duplicate_normalized_title_rows': int(frame.title.map(b.group_key).duplicated(keep=False).sum()),
                      'year_min': int(frame.year.min()), 'year_max': int(frame.year.max())})
    pd.DataFrame(audit).to_csv(out / 'data_audit.csv', index=False)
    write_json(out / 'verified_evidence.json', evidence)
    write_json(out / 'provenance.json', {'source_runs': paths,
               'source_sha256': {str(Path(p) / n): sha(Path(p) / n) for p in paths for n in ['oof.csv', 'fold_scores.csv']},
               'script_sha256': sha(__file__), 'output_sha256': {p.name: sha(p) for p in out.glob('*.csv')},
               'notes': ['No training or parameter selection.', 'Mean of per-fold metrics; not metric on pooled cross-fold rankings.',
                         'Representative cases: top two selected Label-1 and highest-label excluded papers per primary fold.',
                         'Venue scores rerank within each fold/venue; they are diagnostics, not additive score components.',
                         'Both seeds are development CV; public feedback is not an independent generalization test.']})
    return {'output': str(out.relative_to(ROOT)), 'csv_tables': len(list(out.glob('*.csv')))}




