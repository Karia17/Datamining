"""Audit and summarize completed SPECTER2 development runs without changing them."""
import json
import sys
from pathlib import Path

# Cho phép import module gốc khi chạy trực tiếp script này.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import optimize_ensemble as b


def run():
    root=Path('runs/specter2_analysis');root.mkdir(exist_ok=True)
    names=['specter2_round1','specter2_seed20261113','specter2_joint_round2','specter2_author_round3','specter2_round1_replay']
    summaries=[];audits={}
    te=pd.read_csv('test_clean.csv',dtype=str)
    for name in names:
        r=Path('runs')/name
        m=json.loads((r/'run_manifest.json').read_text());assert m['status']=='complete',name
        scores=pd.read_csv(r/'fold_scores.csv');oof=pd.read_csv(r/'oof.csv',dtype={'id':str})
        deviations=[]
        for row in scores.itertuples():
            x=oof[oof.fold==row.fold]
            actual=b.metric((x.Label.to_numpy()-1)/4,x[row.family].to_numpy(),x.id.to_numpy())
            deviations.append(float(np.max(np.abs(actual-np.array([row.Q,row.R,row.S])))))
        for filename in r.glob('submission_*.csv'):
            sub=pd.read_csv(filename,dtype={'id':str})
            assert sub.id.tolist()==te.id.tolist() and list(sub.columns)==['id','priority']
            assert np.isfinite(sub.priority).all() and sub.priority.ge(0).all()
        audits[name]=dict(oof_metric_max_difference=max(deviations),submissions_valid=True)
        summary=pd.read_csv(r/'comparison.csv').assign(experiment=name,seed=m['seed'])
        piv=scores.pivot(index='fold',columns='family',values='S')
        summary['fold_wins_vs_baseline']=[int((piv[f]>piv.baseline).sum()) for f in summary.family]
        summaries.append(summary)
    all_scores=pd.concat(summaries,ignore_index=True);all_scores.to_csv(root/'round_summaries.csv',index=False)
    original=Path('runs/specter2_round1');replay=Path('runs/specter2_round1_replay')
    repeat={f:(original/f).read_bytes()==(replay/f).read_bytes() for f in ['fold_scores.csv','oof.csv','submission_candidate.csv']}
    assert all(repeat.values()),repeat
    (root/'verification.json').write_text(json.dumps(dict(audits=audits,replay_byte_equal=repeat),indent=2))
    rows=['# SPECTER2 — kết quả sau khi nhận cache Colab','',
          '**Chưa đạt mục tiêu S > 0.66600. Vòng đầu tăng nhẹ trên cả hai seed; hai mở rộng CPU chưa tốt hơn.**','',
          '| Thử nghiệm | Seed | Phương án | S mean | Chênh baseline | Fold thắng |',
          '|---|---:|---|---:|---:|---:|']
    for x in all_scores.itertuples():
        if x.experiment.endswith('replay') or x.family=='abstract_same_title_rule':continue
        rows.append(f'| {x.experiment} | {x.seed} | {x.family} | {x.S_mean:.9f} | {x.delta_vs_baseline:+.9f} | {x.fold_wins_vs_baseline}/5 |')
    rows += ['', '## Kiểm tra và diễn giải', '',
        '- Cache từ Tesla T4 hợp lệ, đúng 3.090 ID/split; hash khớp lần chạy của người dùng.',
        '- Tính lại Q/R/S từ OOF khớp kết quả lưu. Mọi submission đều đúng 596 ID, thứ tự, priority hữu hạn và không âm.',
        '- Replay vòng đầu từ cấu hình đã lưu: fold scores, OOF và submission_candidate.csv khớp byte.',
        '- Full-train inner CV vòng đầu chọn title-only: SVR C=3, gamma_factor=1, nhánh SPECTER2 25%, baseline 75%, threshold=-0.3.',
        '- Dòng title_abstract có S cao nhất ở seed chính nhưng không phải cấu hình được full-train inner CV chọn. Không chọn ứng viên chỉ dựa vào outer maximum.',
        '- Khi giữ rule title-only để thay văn bản bằng abstract, S chính=0.647184271 và seed phụ=0.641863428: chưa chứng minh abstract hiện có giúp ổn định.',
        '- Joint kernel và author kernel đều kém quy trình vòng đầu; không chạy thêm seed cho hai hướng này trong vòng hiện tại.',
        '- Các fold đã được dùng để phát triển; hai seed không phải hai test độc lập. Chưa có điểm Kaggle mới.',
        '- Giữ results/submission_retained.csv Public 0.65785. Ứng viên mới chỉ để người dùng xem, không tự nộp.',
        '', '## Tiếp theo', '',
        'Đã chuẩn bị SPECTER2_Regression_Colab.ipynb và specter2_regression_input.zip, giữ nguyên văn bản và base model,',
        'chỉ thay adapter proximity bằng regression để kiểm chứng tác động. Adapter được ghim revision; đã chạy thử 3 bài trên CPU.',
        'Người dùng chạy GPU trên Colab rồi trả specter2_regression_cache.zip. Xem SPECTER2_REGRESSION_HUONG_DAN.md.',
        'Nguồn chính thức: https://huggingface.co/allenai/specter2_regression . Chưa có điểm của adapter mới trên dataset.',
        'Khi nhận cache: đánh giá cùng folds/grid, tiếp tục phân tích OOF; nếu vượt mốc thì replay và báo seed 20261113.']
    (root/'REPORT.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    state=json.loads(Path('runs/STATUS.json').read_text())
    state.update(status='waiting_for_regression_colab_cache',active_runs=[],round1_replay_verified=True,
        round1_secondary_seed_procedure_S=float(all_scores.query("experiment=='specter2_seed20261113' and family=='inner_selected'").S_mean.iloc[0]),
        next_notebook='SPECTER2_Regression_Colab.ipynb',next_input_bundle='specter2_regression_input.zip',expected_return='specter2_regression_cache.zip',
        next_command='.venv/Scripts/python.exe evaluate_specter2.py --cache-zip specter2_regression_cache.zip --model-lock runs/specter2_regression_preparation/model_lock.json --out runs/specter2_regression_round4')
    Path('runs/STATUS.json').write_text(json.dumps(state,indent=2))
    print(all_scores[['experiment','family','S_mean']].to_string(index=False));print('Replay:',repeat)


if __name__=='__main__':run()
