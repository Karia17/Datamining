"""Record completed continuation experiments without treating partial CV as a result."""
import json
from pathlib import Path
import pandas as pd

RUNS=['specter2_dual_round6','expanded_abstract_tfidf_round9','specter2_capacity_round10',
      'minilm_abstract_round11','specter2_recall_target_round12','specter2_recall_target_seed20261113',
      'specter2_recall_target_round12_replay','minilm_expanded_round13']


def run():
    root=Path('runs/continuation_analysis');root.mkdir(exist_ok=True)
    results=[];active=[]
    for name in RUNS:
        folder=Path('runs')/name
        if not (folder/'run_manifest.json').exists():continue
        manifest=json.loads((folder/'run_manifest.json').read_text())
        if manifest['status']!='complete':
            active.append(name);continue
        table=pd.read_csv(folder/'comparison.csv').set_index('family')
        results.append(dict(run=name,seed=manifest['seed'],procedure_S=manifest['procedure_S'],
            Q=table.loc['inner_selected','Q_mean'],R=table.loc['inner_selected','R_mean'],
            title_only_S=table.loc['title_only','S_mean'],title_abstract_S=table.loc['title_abstract','S_mean']))
    pd.DataFrame(results).to_csv(root/'comparison.csv',index=False)
    text=['# Tiếp tục sau khi lưu OpenAlex key — 13/11/2026','',
          'Lỗi relay trong ứng dụng không làm mất các kết quả đã ghi. Tiến trình lấy metadata được kiểm tra và tiếp tục, không khởi chạy trùng.',
          '', '| Run | Seed | S quy trình | Q | R | S title-only | S title+abstract |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for row in results:
        text.append('| '+row['run']+' | '+str(row['seed'])+' | '+' | '.join(
            f"{row[k]:.9f}" for k in ['procedure_S','Q','R','title_only_S','title_abstract_S'])+' |')
    text.extend(['','S quy trình là toàn bộ lựa chọn họ mô hình bằng inner CV. Không dùng maximum của các họ trên outer CV để thay số này.',
        'Mục tiêu dùng S chưa làm tròn > 0.66600. Các folds đã được xem trong phát triển; đây không phải đánh giá độc lập.',
        '', '## Giả thuyết và kết quả kiểm tra',
        '',
        '- Vòng 9: thêm 38 abstract cho TF-IDF chưa giúp; S=0.644598572688817. Đối chứng title-only khớp vòng 7.',
        '- Vòng 10: cả 5 inner folds vòng 6 chọn C ở biên trên 3. Mở rộng C=10/30 và gamma=0.5/1; quy trình đạt 0.6511566265908943, chưa vượt vòng 6.',
        '- Vòng 11: MiniLM dùng đúng 1.604 abstract cũ, chạy encoder CPU có revision/hash cố định. Chỉ thay encoder để kiểm tra giá trị văn bản; không tải model mới.',
        '- Vòng 12: vòng 6 bỏ sót 200/514 bài Label=2 nhưng chỉ 4/272 bài Label=5. Thử target (gain + bonus*worthwhile)/(1+bonus), bonus=0/0.25/0.5 chọn bằng inner CV; bonus=0 là đối chứng.',
        '- Mọi nhãn validation được giữ ngoài fitting. Số liệu phân tích lỗi ở selection_by_label.csv chỉ dùng tạo giả thuyết phát triển.',
        '- Vòng 12 đạt S=0.6530693773484545 trên seed chính. Dù giả thuyết nhắm vào recall, kết quả thực tế tăng Q từ 0.554719 lên 0.566549 và giảm R từ 0.790100 xuống 0.772492 so với vòng 6. Lấy lại 29 bài worthwhile nhưng mất 57 bài khác; không kết luận recall đã tăng.',
        '', '## Abstract và OpenAlex', '',
        'Key đã xác thực. Cập nhật fetcher: cache tiếp tục dùng lại, giới hạn số truy vấn mới, khoảng cách mặc định 3.2 giây và 1 worker; nếu gặp 429 thì lưu lý do/Retry-After đã che key và dừng truy vấn mới.',
        'Tài liệu OpenAlex mô tả tài khoản mới giới hạn tốc độ chi tiêu 0.10 USD/5 phút trong USD đầu tiên. Đây là giả thuyết giải thích 429 trước đó; không có body cũ để khẳng định nguyên nhân.',
        'Nguồn: https://help.openalex.org/api/authentication/ . Chỉ sử dụng hạn mức miễn phí, không nâng cấp hay mua credit.'])
    latest=None
    for name in ['expanded_text_preparation','expanded_text_round10','expanded_text_round11']:
        folder=Path('runs')/name
        if not (folder/'abstract_manifest.json').exists():continue
        m=json.loads((folder/'abstract_manifest.json').read_text())
        text.append(f"- {name}: {m['abstract_count']}/3090 abstract, thêm {m['added']} so với bản gốc 1604; train={m['coverage']['train']['with_abstract']}, test={m['coverage']['test']['with_abstract']}.")
        latest=(name,m)
    for name in ['openalex_paced_round10','openalex_paced_round11']:
        path=Path('runs')/name/'abstract_manifest.json'
        if path.exists():
            m=json.loads(path.read_text())
            text.append(f"- {name}: hoàn tất, lỗi ghi nhận={len(m['failures'])}, hoãn {m['deferred_title_queries']} truy vấn do giới hạn mỗi đợt.")
        elif path.parent.exists():active.append(name)
    text.extend(['','Abstract mới cần title chuẩn hóa khớp và năm lệch tối đa 1, lưu nguồn/DOI; giữ nguyên toàn bộ abstract gốc. Metadata test chỉ dùng tìm văn bản công khai, không dùng nhãn test hay fit thống kê trên test.',
        '', '## Kiểm chứng và bước tiếp', '',
        '16 kiểm thử đã qua: cache đổi thứ tự ID, cache hỏng/trùng ID, thiếu abstract giữ nguyên title vector, key bị che trong log 429, và thay nhãn validation không đổi prediction. Xem tests.json.',
        'Điểm Q/R/S được tính lại từ OOF; CSV ứng viên phải có đúng 596 ID theo thứ tự, priority hữu hạn và không âm. Bằng chứng audit nằm trong runs/regression_analysis/verification.json.',
        'Ứng viên vòng 12: runs/specter2_recall_target_round12/submission_candidate.csv. Giữ nguyên cả ứng viên vòng 6 và results/submission_retained.csv; chưa nộp Kaggle. Chưa yêu cầu chạy lại Colab.',
        'Tiếp tục thu thập phần abstract chưa truy vấn trong hạn mức miễn phí; khi có snapshot đủ lớn, đối chứng encoder trên CPU trước khi chuẩn bị thêm GPU.',
        'Nếu có cấu hình vượt mục tiêu, replay cấu hình đã lưu và đánh giá seed 20261113.'])
    if active:text.append('Tiến trình còn chạy lúc ghi báo cáo: '+', '.join(active)+'.')
    (root/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    path=Path('runs/STATUS.json');status=json.loads(path.read_text())
    best=max((r for r in results if r['seed']==20261111 and not r['run'].endswith('_replay')),key=lambda row:row['procedure_S'])
    status.update(status='running_local_experiments' if active else 'local_rounds_complete_target_unmet',
        active_runs=active,latest_report=str(root/'REPORT.md'),openalex_key_validated=True,
        current_best_development_procedure_S=best['procedure_S'],best_development_procedure_S=best['procedure_S'],
        current_best_run='runs/'+best['run'],next_notebook=None,next_input_bundle=None,
        next_step='Continue bounded missing-abstract retrieval, then controlled CPU encoder comparison; replay and seed 20261113 if the target is exceeded.',
        next_command='.venv/Scripts/python.exe -u prepare_specter_inputs.py --require-key --out runs/openalex_paced_round12 --max-new-searches 150')
    if latest:status.update(abstracts=latest[1]['abstract_count'],latest_papers='runs/'+latest[0]+'/papers.csv')
    replay_path=root/'replay_verification.json'
    if replay_path.exists():
        replay=json.loads(replay_path.read_text())
        text.extend(['', 'Replay vòng 12: '+('khớp byte cả fold_scores.csv, oof.csv và submission_candidate.csv.' if replay['all_equal'] else 'không khớp; xem replay_verification.json.')])
        status['recall_target_replay_verified']=replay['all_equal']
        (root/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    for row in results:status[row['run']+'_procedure_S']=row['procedure_S']
    path.write_text(json.dumps(status,indent=2))
    print(pd.DataFrame(results).to_string(index=False))
    print('Active:',active)


if __name__=='__main__':run()
