"""Audit the next experiments and export only a candidate passing both local seeds."""
import json
import sys
from pathlib import Path

# Cho phép import công cụ validation khi chạy trực tiếp từ gốc repo.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from scripts.validation.export_kaggle_candidate import audit_run,validate_csv,write_immutable,sha

ROOT=Path('runs/kaggle_067_20261113')


def run():
    plan=json.loads((ROOT/'plan.json').read_text())
    train=pd.read_csv('train.csv',dtype=str);test=pd.read_csv('test_clean.csv',dtype=str)
    scores={};manifests={};folds={};active=[];eligible=[]
    refs=[plan['reference_main'],plan['reference_secondary']]
    for path in refs:
        manifests[path],scores[path],folds[path]=audit_run(path,train,test)
    for experiment in plan['experiments']:
        for key in ['main','secondary']:
            path=experiment[key];marker=Path(path)/'run_manifest.json'
            if not marker.exists():continue
            if json.loads(marker.read_text())['status']!='complete':
                active.append(path);continue
            manifests[path],scores[path],folds[path]=audit_run(path,train,test)
            ref=refs[0 if key=='main' else 1]
            assert folds[path]==folds[ref]
        main,secondary=experiment['main'],experiment['secondary']
        if main in scores and secondary in scores:
            if scores[main]['S']>scores[refs[0]]['S']+1e-12 and scores[secondary]['S']>scores[refs[1]]['S']+1e-12:
                eligible.append(experiment)
    pd.DataFrame([dict(run=p,seed=manifests[p]['seed'],**v) for p,v in scores.items()]).to_csv(ROOT/'comparison.csv',index=False)
    text=['# Tối ưu tiếp sau Public 0.66969','',
          'Điểm 0.66969 do người dùng cung cấp qua ảnh, file trên Kaggle tên submission(7).csv. Theo ngữ cảnh người dùng, tương ứng submission_best_20261113.csv; chưa có remote bytes để đối chiếu độc lập.',
          'Bản local được giữ tại runs/kaggle_feedback_20261113/submission_public_0_66969.csv.',
          'Không suy nhãn, membership hoặc mức đóng góp từng dòng từ phản hồi Kaggle. Tham số/ngưỡng chọn bằng inner CV; hai seed đều là CV phát triển.',
          '', '| Run | Seed | Q | R | S |','|---|---:|---:|---:|---:|']
    for path,values in scores.items():
        text.append('| '+Path(path).name+' | '+str(manifests[path]['seed'])+' | '+' | '.join(f"{values[k]:.9f}" for k in ['Q','R','S'])+' |')
    text.extend(['',
        '- Vòng 14: đồng nhất target worthwhile/gain cho TF-IDF, MiniLM, MPNet và SPECTER2; bonus=0 là đối chứng.',
        '- Vòng 15: trung bình các SVR gần nhau trước khi chọn trọng số/ngưỡng; mục tiêu giảm dao động do chọn tham số.',
        '- Vòng 16: chọn epsilon 0.01/0.05/0.1 trong inner CV, giữ cùng kernel và các target bonus.',
        '- Vòng 17: Kernel Ridge với alpha 0.03/0.1/0.3/1, target được trừ trung bình train fold; đối chứng squared loss trên cùng kernel.',
        '- Vòng 18: phạt mức dao động của cải thiện S giữa inner folds với hệ số cố định 0.5; không cải thiện seed chính.',
        '- Vòng 19: giới hạn quy trình ở title-only hoặc baseline. Hạn chế này được chọn sau khi quan sát OOF trước đó, không phải kiểm định độc lập. C/bonus/epsilon/trọng số/ngưỡng vẫn chọn trong inner CV.',
        '- Không bổ sung dữ liệu test/nhãn ngoài; dùng nguyên cache đóng băng trước đây. Mọi preprocessing và chuẩn hóa fit trên train fold.',
        '- Đã kiểm tra thay nhãn validation không đổi dự đoán và các điểm đầu/cuối của phép trộn.'])
    chosen=None
    if eligible:
        chosen=max(eligible,key=lambda e:(scores[e['main']]['S']+scores[e['secondary']]['S'])/2)
        main=Path(chosen['main']);replay=main.with_name(main.name+'_replay')
        replay_ready=(replay/'run_manifest.json').exists() and json.loads((replay/'run_manifest.json').read_text())['status']=='complete'
        if (replay/'run_manifest.json').exists() and not replay_ready:active.append(replay.as_posix())
        if replay_ready and not active:
            checks={name:sha(main/name)==sha(replay/name) for name in ['fold_scores.csv','oof.csv','submission_candidate.csv']}
            assert all(checks.values())
            sub=validate_csv(main/'submission_candidate.csv',test)
            previous=validate_csv('submission_best_20261113.csv',test)
            output=Path('submission_next_067_20261113.csv')
            write_immutable(output,(main/'submission_candidate.csv').read_bytes())
            write_immutable(ROOT/'submission.csv',output.read_bytes())
            decision=dict(plan_sha256=sha(ROOT/'plan.json'),source_run=main.as_posix(),
                source_script=chosen['script'],selected_family=manifests[main.as_posix()]['winner_by_full_train_inner'],
                full_train_rules=json.loads((main/'final_choices.json').read_text()),
                model_grid=json.loads((main/'design.json').read_text())['grid'],
                source_design_sha256=sha(main/'design.json'),source_manifest_sha256=sha(main/'run_manifest.json'),
                output=str(output),sha256=sha(output),rows=len(sub),positive=int(sub.priority.gt(0).sum()),
                differs_from_reported_candidate=sha(output)!=sha('submission_best_20261113.csv'),
                changed_priorities=int(sub.priority.ne(previous.priority).sum()),
                selected_added=int((sub.priority.gt(0)&previous.priority.eq(0)).sum()),
                selected_removed=int((sub.priority.eq(0)&previous.priority.gt(0)).sum()),
                reference_reported_public_score=.66969,candidate_public_score=None,
                primary_S=scores[chosen['main']]['S'],secondary_S=scores[chosen['secondary']]['S'],
                external_sources=['https://huggingface.co/allenai/specter2',
                    'https://huggingface.co/allenai/specter2_regression',
                    'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2',
                    'https://huggingface.co/sentence-transformers/all-mpnet-base-v2'],
                test_metadata_use='Frozen per-record title encoding and ID alignment. No fitted test statistics, hidden labels or membership inference.',
                replay_checks=checks,results=scores,automatic_submission=False,
                development_caveat='No guaranteed 0.67 Public; both seed results are observed development CV.')
            write_immutable(ROOT/'decision.json',(json.dumps(decision,indent=2)+'\n').encode())
            text.extend(['', '**Ứng viên tiếp theo: '+str(output)+'**',
                f"Đúng {len(sub)} ID test theo thứ tự; {int(sub.priority.gt(0).sum())} priority dương, còn lại bằng 0. Tất cả hữu hạn, không âm.",
                'Q/R/S tính lại từ OOF khớp. Replay khớp byte. Cấu hình cuối chọn bằng full-train inner CV.',
                f"So với bản 0.66969: {decision['changed_priorities']} priority thay đổi; thêm {decision['selected_added']} bài được chọn, bỏ {decision['selected_removed']} bài.",
                'Chưa có điểm Kaggle cho ứng viên này; người dùng xem rồi nộp. Không thay bản đã đạt 0.66969.'])
            text.extend(['','Nguồn encoder đóng băng: '+', '.join(decision['external_sources']),
                         'Ứng viên title-only không dùng bộ abstract mở rộng. Metadata test chỉ dùng mã hóa từng tiêu đề và ghép ID; không fit trên test.'])
        else:text.append('Ứng viên qua hai seed; đang chờ replay hoặc các thử nghiệm còn chạy.')
    else:text.append('Chưa có ứng viên hoàn tất vượt reference trên cả hai seed; giữ bản Public 0.66969.')
    if active:text.append('Đang chạy: '+', '.join(active))
    (ROOT/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    (ROOT/'audit.json').write_text(json.dumps(dict(runs=scores,active=active,eligible=eligible),indent=2))
    status_path=Path('runs/STATUS.json');status=json.loads(status_path.read_text())
    status.update(active_runs=active,latest_report=str(ROOT/'REPORT.md'),
        status='optimizing_toward_kaggle_0_67' if active else 'awaiting_candidate_validation' if chosen else 'new_local_experiments_complete')
    if (ROOT/'decision.json').exists():
        d=json.loads((ROOT/'decision.json').read_text())
        status.update(status='next_067_candidate_ready',current_candidate=d['output'],candidate_public_score=None,
            candidate_source_run=d['source_run'],submission_decision=str(ROOT/'decision.json'),
            current_best_run=d['source_run'],current_best_development_procedure_S=d['primary_S'],
            best_development_procedure_S=d['primary_S'],best_secondary_S=d['secondary_S'],
            remaining_to_target=.666-d['primary_S'],next_step='User reviews and uploads the next candidate; measure aggregate Public score.',next_command=None)
    status_path.write_text(json.dumps(status,indent=2))
    print(pd.read_csv(ROOT/'comparison.csv').to_string(index=False))
    print('Eligible:',[e['main'] for e in eligible]);print('Active:',active)


if __name__=='__main__':run()
