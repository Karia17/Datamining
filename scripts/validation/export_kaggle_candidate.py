"""Audit both seed comparisons and export one candidate under a predeclared rule."""
import hashlib
import json
import sys
from pathlib import Path

# Cho phép import module gốc khi chạy trực tiếp script này.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import optimize_ensemble as b

ROOT=Path('runs/kaggle_candidate_20261113')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_run(path,train,test):
    path=Path(path)
    manifest=json.loads((path/'run_manifest.json').read_text())
    assert manifest['status']=='complete',f'Incomplete run: {path}'
    expected=json.loads(Path('results/run_manifest.json').read_text())['input_sha256']
    assert manifest['input_sha256']==expected
    assert all(sha(fn)==digest for fn,digest in expected.items())
    scores=pd.read_csv(path/'fold_scores.csv')
    oof=pd.read_csv(path/'oof.csv',dtype={'id':str})
    assert oof.id.tolist()==train.id.tolist() and oof.id.is_unique
    assert np.array_equal(oof.Label.to_numpy(int),train.Label.to_numpy(int))
    folds=json.loads((path/'fold_manifest.json').read_text())
    assert sorted(oof.fold.unique().tolist())==[0,1,2,3,4]
    for fold in folds:
        assert np.flatnonzero(oof.fold.to_numpy()==fold['fold']).tolist()==sorted(fold['valid'])
    errors=[]
    for row in scores.itertuples():
        part=oof[oof.fold==row.fold]
        actual=b.metric((part.Label.to_numpy()-1)/4,part[row.family].to_numpy(),part.id.to_numpy())
        errors.append(float(np.max(np.abs(actual-[row.Q,row.R,row.S]))))
    assert max(errors)<1e-12
    summary=scores.groupby('family')[['Q','R','S']].mean()
    score=float(summary.loc['inner_selected','S'])
    assert abs(score-manifest['procedure_S'])<1e-12
    for subpath in path.glob('submission_*.csv'):
        validate_csv(subpath,test)
    return manifest,dict(S=score,Q=float(summary.loc['inner_selected','Q']),
        R=float(summary.loc['inner_selected','R']),max_metric_error=max(errors)),folds


def validate_csv(path,test):
    data=pd.read_csv(path,dtype={'id':str})
    assert list(data.columns)==['id','priority']
    assert len(data)==596 and data.id.is_unique and data.id.tolist()==test.id.tolist()
    assert np.isfinite(data.priority.to_numpy(float)).all() and data.priority.ge(0).all()
    return data


def write_immutable(path,content):
    path=Path(path)
    if path.exists():
        assert path.read_bytes()==content,f'Refusing to replace existing artifact: {path}'
    else:path.write_bytes(content)


def run():
    plan=json.loads((ROOT/'selection_plan.json').read_text())
    train=pd.read_csv('train.csv',dtype=str)
    test=pd.read_csv('test_clean.csv',dtype=str)
    results={};manifests={};folds={}
    for arm in ['reference','challenger']:
        for seed,path in plan[arm].items():
            manifests[path],results[path],folds[path]=audit_run(path,train,test)
            assert manifests[path]['seed']==int(seed)
    deltas={}
    for seed in ['20261111','20261113']:
        ref=plan['reference'][seed];chall=plan['challenger'][seed]
        assert folds[ref]==folds[chall], 'Comparisons require identical folds.'
        if seed=='20261111':
            assert folds[ref]==json.loads(Path('results/fold_manifest.json').read_text())
        deltas[seed]=results[chall]['S']-results[ref]['S']
    promote=all(delta>1e-12 for delta in deltas.values())
    arm='challenger' if promote else 'reference'
    chosen=Path(plan[arm]['20261111'])
    replay=chosen.with_name(chosen.name+'_replay')
    assert json.loads((replay/'run_manifest.json').read_text())['status']=='complete'
    replay_checks={name:sha(chosen/name)==sha(replay/name)
                   for name in ['fold_scores.csv','oof.csv','submission_candidate.csv']}
    assert all(replay_checks.values())
    selected=manifests[chosen.as_posix()]['winner_by_full_train_inner']
    assert sha(chosen/'submission_candidate.csv')==sha(chosen/f'submission_{selected}.csv')
    sub=validate_csv(chosen/'submission_candidate.csv',test)
    output=Path('submission_best_20261113.csv')
    for target in [output,ROOT/'submission.csv']:
        write_immutable(target,(chosen/'submission_candidate.csv').read_bytes())
        validate_csv(target,test)
    retained=validate_csv('results/submission_retained.csv',test)
    final_rule=json.loads((chosen/'final_choices.json').read_text())[selected]
    final_config=None if final_rule['model']=='baseline' else json.loads(
        (chosen/'design.json').read_text())['grid'][int(final_rule['model'].split(':')[-1])]
    evidence=dict(selection_plan_sha256=sha(ROOT/'selection_plan.json'),chosen_arm=arm,
        selected_run=chosen.as_posix(),selected_family=selected,
        selected_full_train_rule=final_rule,selected_model_config=final_config,
        challenger_delta_vs_reference=deltas,results=results,replay_checks=replay_checks,
        output=str(output),sha256=sha(output),rows=len(sub),selected=int(sub.priority.gt(0).sum()),
        excluded=int(sub.priority.eq(0).sum()),exact_test_id_order=True,finite_nonnegative=True,
        selection_changes_vs_historical=dict(added=int((sub.priority.gt(0)&retained.priority.eq(0)).sum()),
                                             removed=int((sub.priority.eq(0)&retained.priority.gt(0)).sum())),
        input_sha256=json.loads(Path('results/run_manifest.json').read_text())['input_sha256'],
        historical_submission_sha256=sha('results/submission_retained.csv'),
        source_files_sha256={str(chosen/name):sha(chosen/name) for name in
            ['run_manifest.json','design.json','final_choices.json','choices.json','fold_scores.csv','oof.csv','submission_candidate.csv']},
        external_sources=['https://huggingface.co/allenai/specter2',
            'https://huggingface.co/allenai/specter2_regression','https://help.openalex.org/api/'],
        test_metadata_use='Frozen per-record text encoding and ID alignment. No test labels, fitted test statistics, or membership inference.',
        kaggle_submitted=False,public_score=None,
        development_caveat='Observed development folds; the exported candidate has no measured Kaggle score yet.',
        next_step='User reviews and uploads the exported CSV to Kaggle; record aggregate score with this SHA-256.')
    write_immutable(ROOT/'decision.json',(json.dumps(evidence,indent=2)+'\n').encode())
    report=['# File nộp thử Kaggle — 13/11/2026','',
        '**File cần upload: submission_best_20261113.csv**','',
        '| Quy trình | S seed 20261111 | S seed 20261113 |','|---|---:|---:|']
    for name in ['reference','challenger']:
        report.append('| '+('Vòng 12' if name=='reference' else 'Vòng 13: tinh chỉnh tỷ trọng/ngưỡng')+
            ' | '+' | '.join(f"{results[plan[name][s]]['S']:.9f}" for s in ['20261111','20261113'])+' |')
    report.extend(['',
        ('Chọn vòng 13 vì cải thiện trên cả hai seed.' if promote else 'Giữ vòng 12 vì vòng 13 không cải thiện trên cả hai seed.'),
        'Tiêu chí này được lưu trong selection_plan.json trước khi chạy vòng 13. Tham số/ngưỡng mỗi fold và lần fit cuối chọn bằng inner CV.',
        f"CSV đã kiểm tra: {len(sub)} ID đúng thứ tự, {int(sub.priority.gt(0).sum())} priority dương, {int(sub.priority.eq(0).sum())} priority bằng 0; không có NaN/Inf hoặc giá trị âm.",
        'Q/R/S được tính lại từ OOF và khớp kết quả lưu. Replay cấu hình được chọn khớp byte ở fold_scores.csv, oof.csv và submission_candidate.csv.',
        'Chưa nộp Kaggle; chưa biết điểm thực tế. Mục tiêu local >0.66600 được xét riêng với điểm Public.',
        '', '## Nguồn dữ liệu',
        'Hai cache SPECTER2 đã có được giữ nguyên; không dùng snapshot abstract mới 1.786 bài trong lần này. Encoder đóng băng; chỉ học nhãn train.',
        'Metadata test chỉ dùng mã hóa văn bản từng bài và ghép ID, không fit thống kê trên test. Nguồn ngoài và SHA-256 lưu trong decision.json.',
        '', '## Cách dùng',
        'Trên trang cuộc thi Kaggle, chọn Submit Predictions, upload submission_best_20261113.csv và gửi. Sau khi Kaggle chấm xong, lưu điểm Public cùng file này để so sánh; không suy nhãn hoặc Public/Private membership từ điểm.',
        '', f"SHA-256: {sha(output)}"])
    write_immutable(ROOT/'REPORT.md',('\n'.join(report)+'\n').encode('utf-8'))
    status_path=Path('runs/STATUS.json');status=json.loads(status_path.read_text())
    status.update(status='candidate_ready_for_user_kaggle_trial',active_runs=[],
        current_candidate=str(output),candidate_source_run=chosen.as_posix(),
        submission_decision=str(ROOT/'decision.json'),latest_report=str(ROOT/'REPORT.md'),
        kaggle_submitted=False,next_step='User uploads submission_best_20261113.csv to Kaggle and reports the aggregate Public score.',
        next_command=None)
    if promote:
        best=results[plan[arm]['20261111']]['S']
        status.update(current_best_run=chosen.as_posix(),current_best_development_procedure_S=best,
                      best_development_procedure_S=best,remaining_to_target=.666-best)
    status['refined_blend_scores']={seed:results[path]['S'] for seed,path in plan['challenger'].items()}
    status_path.write_text(json.dumps(status,indent=2))
    print(json.dumps({key:evidence[key] for key in ['chosen_arm','selected_run','output','sha256','rows','selected','excluded','challenger_delta_vs_reference']},indent=2))


if __name__=='__main__':run()
