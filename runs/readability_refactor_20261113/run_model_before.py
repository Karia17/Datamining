"""Entry point for the frozen CO3029 model and its report evidence.

Run from any working directory. Every new output must be a fresh directory
under runs/. Historical runners and completed experiment evidence stay intact.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import unittest
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'config/final_model.json'


def setup():
    os.chdir(ROOT)
    for folder in ['scripts/analysis', 'scripts/experiments', 'scripts/preparation', 'tests']:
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
    import numpy as np
    import pandas as pd
    import optimize_ensemble as b
    from export_kaggle_candidate import audit_run
    cfg = read_json(CONFIG)
    source = Path(cfg['source_run'])
    manifest = read_json(source / 'run_manifest.json')
    design = read_json(source / 'design.json')
    checks = {}
    files = dict(manifest['input_sha256'])
    files.update({str(Path('cache') / k): v for k, v in manifest['baseline_embedding_sha256'].items()})
    files.update({'specter2_cache.zip': design['proximity_cache_sha256'],
                  'specter2_regression_cache.zip': design['regression_cache_sha256'],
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


def predict(output):
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    import evaluate_title_focus as e
    evidence = verify()
    require(evidence['environment']['match'], 'Use requirements.txt versions for byte-exact reproduction.')
    out = fresh_output(output)
    cfg = read_json(CONFIG)
    source = Path(cfg['source_run'])
    final = read_json(source / 'final_choices.json')
    rule = final[cfg['selected_family']]
    started = time.perf_counter()
    train = pd.read_csv('train.csv', dtype=str, keep_default_na=False)
    test = pd.read_csv('test_clean.csv', dtype=str, keep_default_na=False)
    for frame in [train, test]:
        frame.title = frame.title.map(e.b.clean_title)
    emb, _ = e.load_cache('specter2_regression_cache.zip', train, test,
                          'runs/specter2_regression_preparation/model_lock.json')
    frame = pd.concat([train, test], ignore_index=True)
    banks = [e.b.Predictions(frame, np.load(f'cache/{name}_74ac9e973bcd0e15.npy'), out)
             for name in ['minilm', 'mpnet']]
    with threadpool_limits(limits=1):
        pred = e.model_predictions(emb, frame, np.arange(len(train)), np.arange(len(train), len(frame)), banks)
        sub = pd.DataFrame({'id': test.id, 'priority': e.priority(pred, rule)})
        e.b.validate_submission(sub, test, out / 'submission.csv')
    result = {'operation': 'refit_frozen_rule_on_all_train', 'source_run': cfg['source_run'], 'rule': rule,
              'seconds_cache_load_and_fit_predict': time.perf_counter() - started,
              'submission_sha256': sha(out / 'submission.csv'),
              'matches_selected_submission': sha(out / 'submission.csv') == cfg['submission_sha256'],
              'rows': len(sub), 'positive': int(sub.priority.gt(0).sum()),
              'environment': versions(), 'platform': platform.platform(), 'processor': platform.processor(),
              'logical_cpus': os.cpu_count(), 'training_threads': 1,
              'timing_scope': 'Existing caches; excludes encoder inference, installation, CV and initial verification.'}
    write_json(out / 'verification.json', result)
    require(result['matches_selected_submission'], 'Refit differs; see verification.json. Retained CSV unchanged.')
    return result


def replay(output, seed):
    import evaluate_title_focus as e
    evidence = verify()
    require(evidence['environment']['match'], 'Use requirements.txt versions for byte-exact replay.')
    cfg = read_json(CONFIG)
    source = Path(cfg['source_run'] if seed == 20261111 else cfg['secondary_run'])
    out = fresh_output(output)
    # The core runner's --main guard records an absolute path in design.json.
    # verify() checks the source bytes independently; run() checks all input/grid
    # fingerprints. Preserve the original design and record the current root below.
    (out / 'design.json').write_bytes((source / 'design.json').read_bytes())
    started = time.perf_counter()
    e.run(SimpleNamespace(out=str(out.relative_to(ROOT)), seed=seed, replay=str(source),
                          cache_zip='specter2_regression_cache.zip',
                          model_lock='runs/specter2_regression_preparation/model_lock.json'))
    checks = {name: sha(source / name) == sha(out / name)
              for name in ['fold_scores.csv', 'oof.csv', 'submission_candidate.csv']}
    result = {'source_run': str(source), 'seed': seed, 'checks': checks,
              'seconds': time.perf_counter() - started, 'current_root': str(ROOT), 'environment': versions()}
    write_json(out / 'replay_verification.json', result)
    require(all(checks.values()), 'Replay mismatch; inspect replay_verification.json.')
    return result


def report_assets(output):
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


def main():
    setup()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('verify', help='Verify inputs, source, submitted CSV and saved OOF/replay; no training.')
    for name in ['predict', 'replay', 'report-assets']:
        sub = commands.add_parser(name)
        sub.add_argument('--out', required=True, help='A NEW directory under runs/.')
        if name == 'replay':
            sub.add_argument('--seed', type=int, choices=[20261111, 20261113], default=20261111)
    commands.add_parser('test', help='Run existing pipeline tests with relocated import paths.')
    commands.add_parser('prepare-baseline', help='Regenerate MiniLM/MPNet caches if missing; requires network and frozen encoders.')
    args = parser.parse_args()
    if args.command == 'verify':
        result = verify()
    elif args.command == 'predict':
        result = predict(args.out)
    elif args.command == 'replay':
        result = replay(args.out, args.seed)
    elif args.command == 'report-assets':
        result = report_assets(args.out)
    elif args.command == 'prepare-baseline':
        from prepare_embeddings import run
        run('train.csv', 'test_clean.csv', 'cache')
        result = {'cache': 'cache', 'next': 'run_model.py verify'}
    else:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_*.py')
            # A historical module imports another TestCase class; deduplicate
            # its discovered test IDs so each check runs exactly once.
            unique = {}
            def collect(item):
                if isinstance(item, unittest.TestSuite):
                    for child in item:
                        collect(child)
                else:
                    unique.setdefault(item.id(), item)
            collect(suite)
            outcome = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unique.values()))
        if not outcome.wasSuccessful():
            raise SystemExit(1)
        result = {'tests_passed': outcome.testsRun}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
