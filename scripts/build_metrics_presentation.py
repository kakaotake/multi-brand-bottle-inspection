"""19-slide presentation covering the explicit training/test visualization checklist."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.util import Inches
from pptx.enum.text import PP_ALIGN
from scripts import build_presentation as design
from scripts.render_presentation import render

ROOT=design.ROOT
OUT=design.OUT
REPORT=ROOT/'results/defect_report'
slide,text,image,card,band,table,rect=design.slide,design.text,design.image,design.card,design.band,design.table,design.rect
TEAL,NAVY,ORANGE,GRAY,PALE=design.TEAL,design.NAVY,design.ORANGE,design.GRAY,design.PALE


def epoch_chart(history, name, title, columns, percent=False, mark_best=False):
    def painter(fig,ax):
        for column,label,color in columns:
            ax.plot(history.epoch,history[column]*(100 if percent else 1),label=label,color=color,linewidth=2)
        if mark_best:
            ax.axvline(23,color='#F6A05D',linestyle='--',label='Best Epoch 23',alpha=.85)
        ax.set(xlabel='Epoch',ylabel='Giá trị (%)' if percent else 'Loss',title=title)
        ax.legend(fontsize=10);ax.grid(alpha=.2)
    return design.chart('metrics_'+name,painter,(6,4))


def pair(s, left, right, labels):
    for x,path,label in zip((.72,6.83),(left,right),labels):
        text(s,label,x,1.96,5.65,.38,18,TEAL,True)
        image(s,path,x,2.46,5.65,3.94)


def main():
    design.prs=Presentation()
    design.prs.slide_width,design.prs.slide_height=Inches(13.333), Inches(7.5)
    design.ledger=[]
    OUT.mkdir(exist_ok=True);design.ASSETS.mkdir(exist_ok=True)
    brand=pd.read_csv(ROOT/'results/training/brand_baseline/results.csv')
    detector=pd.read_csv(REPORT/'training/epoch_metrics.csv')
    metrics=json.loads((REPORT/'test/metrics.json').read_text())
    best=json.loads((REPORT/'training/best_model.json').read_text())
    counts=json.loads((REPORT/'test/detection_counts.json').read_text())
    assert best['best_epoch']==23 and len(best['matched_columns'])==7
    manifest=pd.read_csv(ROOT/'results/data_audit/manifest.csv')
    assets={}
    for key,title in [('box','Box Loss'),('cls','Classification Loss'),('dfl','DFL Loss')]:
        assets[key]=epoch_chart(detector,key,title,[(f'train/{key}_loss','Train','#00897B'),(f'val/{key}_loss','Validation','#F6A05D')])
    metric_info=[('precision','Precision','metrics/precision(B)'),('recall','Recall','metrics/recall(B)'),
                 ('map50','mAP@0.50','metrics/mAP50(B)'),('map95','mAP@0.50:0.95','metrics/mAP50-95(B)')]
    for key,title,column in metric_info:
        assets[key]=epoch_chart(detector,key,title,[(column,title,'#00897B')],True,True)
    ap=pd.read_csv(REPORT/'test/per_class_ap.csv')
    for key,column,title in [('ap50','mAP50','AP@0.50'),('ap95','mAP50_95','AP@0.50:0.95')]:
        def painter(fig,ax,column=column,title=title):
            bars=ax.bar(ap['class'],ap[column]*100,color='#00897B')
            ax.bar_label(bars,fmt='%.1f',padding=4)
            ax.set(title=title,ylabel='AP (%)',ylim=(0,108))
            ax.tick_params(axis='x',rotation=22);ax.grid(axis='y',alpha=.2)
        assets[key]=design.chart('metrics_'+key,painter,(6,4))
    # 01
    s=slide('Đồ án thị giác máy tính','')
    rect(s,7.45,0,5.88,6.75,'C4EBE5')
    text(s,'Nhận diện thương hiệu\nvà kiểm định chất lượng\nchai nước đóng chai',.72,1.45,6.65,2.8,34,NAVY,True)
    text(s,'Huấn luyện · Đánh giá · Kết quả trên ảnh Test',.75,4.43,6.5,.5,18,TEAL,True)
    text(s,'YOLO11 Classification + Detection\nBiểu đồ từ lịch sử thật · Ảnh có dự đoán thật',.75,5.15,6.35,1.0,17)
    cover=ROOT.parent/'data'/manifest[(manifest.brand=='lavie')&(manifest.box_count>0)].iloc[0].image
    image(s,cover,7.8,1.15,4.95,4.85)
    # 02
    s=slide('Nội dung','Bốn phần của đề tài')
    for i,(head,body) in enumerate([
        ('01 · Tiền xử lý','Dữ liệu và chia tập\nKiểm tra annotation\nTrùng ảnh và augmentation'),
        ('02 · Model','YOLO11n-cls\nYOLO11n Detection\nTransfer Learning'),
        ('03 · Chỉ số','Loss từng loại\nP/R và mAP từng chỉ số\nResults YOLO, Validation'),
        ('04 · Kết quả','Bảng chỉ số Test, AP\nConfusion, PR và F1\nẢnh Test: box, lớp, score')]):
        card(s,.7+i*3,2.2,2.8,3.35,head,body)
    band(s,'Tách rõ: chỉ số theo epoch trên validation, đánh giá Test và ảnh dự đoán thực tế.')
    # 03
    s=slide('01 · Tiền xử lý','5.696 ảnh, bốn thương hiệu; chia tập theo nhóm','Nguồn: results/data_audit/manifest.csv; results/resplit/split_summary.json')
    def brand_counts(fig,ax):
        names=['La Vie','Coca-Cola','Ron 88','Other Brand'];vals=[3333,863,1400,100]
        bars=ax.barh(names[::-1],vals[::-1],color='#00897B');ax.bar_label(bars,padding=4)
        ax.set_xlim(0,3800);ax.set_xlabel('Số ảnh');ax.grid(axis='x',alpha=.15)
    p=design.chart('metrics_dataset',brand_counts,(7,4.5))
    image(s,p,.7,2.02,7.0,4.35)
    card(s,8.05,2.1,4.25,3.8,'Train / Validation / Test','Classifier: 4.558 / 569 / 569\nDetector: 1.981 / 495 / 492\nChia nhóm 80/10/10, seed 42\nKhông sửa ảnh và nhãn gốc.')
    # 04
    s=slide('01 · Tiền xử lý','Kiểm tra nhãn, loại ảnh chưa xác minh và tránh rò rỉ','Nguồn: data_audit; annotation_coverage.yaml; training.yaml')
    for i,(head,body) in enumerate([
        ('Annotation','94 ảnh trong review list bị loại khỏi detector.\n2.728 ảnh rỗng nhãn không mặc định là ảnh đạt chuẩn.'),
        ('Chia tập và trùng ảnh','Các nhóm đã xác nhận được giữ cùng split.\nCòn 129.582 cặp ứng viên pHash qua split chưa xác minh.'),
        ('Augmentation','Chỉ áp dụng trên train.\nBiến đổi sáng/màu nhẹ; không lật ngược hoặc crop mất vùng nắp.')]):
        card(s,.7+i*4,2.08,3.8,3.75,head,body)
    band(s,'Kết quả hiện là thăm dò: nhãn chưa đầy đủ và tính độc lập của Test còn cần rà soát.')
    # 05
    s=slide('02 · Model','Hai mô hình: thương hiệu và lỗi sản phẩm','Nguồn: models/*/best.json; configs/training.yaml')
    card(s,.8,2.1,5.6,3.9,'YOLO11n-cls','Nhận diện: lavie, coca, ron88, other_brand\nẢnh 224 × 224 · Transfer Learning\n13 epoch thực tế\nunknown là trạng thái từ chối, không phải lớp thứ năm.')
    card(s,6.7,2.1,5.6,3.9,'YOLO11n Detection','5 lớp: loose_cap, no_cap, label_defect, underfilled, contamination\nẢnh 640 × 640 · 35 epoch thực tế\nAdamW, lr0 = 0,001, batch 16\nĐầu ra: box, tên lỗi và confidence.')
    # 06
    p=epoch_chart(brand,'brand_loss','Classifier: Train / Validation Loss',[
        ('train/loss','Train','#00897B'),('val/loss','Validation','#F6A05D')])
    s=slide('03 · Chỉ số','Classifier: lịch sử huấn luyện và kết quả Test','Nguồn: brand_baseline/results.csv; evaluation/brand_test/metrics.json')
    image(s,p,.72,2.0,7.65,4.5)
    card(s,8.7,2.14,3.7,3.9,'Test · 569 ảnh','Accuracy: 100%\nPrecision / Recall macro: 100%\nMacro / Weighted F1: 100%\nBốn lớp đã học; chưa đánh giá unknown.')
    # 07 — independent graphs by loss type, each showing Train and Validation.
    s=slide('03 · Chỉ số','Detector: Train và Validation Loss theo từng loại','Nguồn: defect_report/training/epoch_metrics.csv · 35 epoch thật')
    for x,key,label in zip((.7,4.75,8.8),('box','cls','dfl'),('Box Loss','Classification Loss','DFL Loss')):
        text(s,label,x,2.0,3.8,.4,18,TEAL,True)
        image(s,assets[key],x,2.65,3.8,3.35)
    text(s,'Ba biểu đồ riêng; mỗi biểu đồ đối chiếu đúng loss Train với loss Validation cùng loại.',.85,6.2,11.55,.36,15,GRAY)
    # 08
    s=slide('03 · Chỉ số','Detector: Precision và Recall theo Epoch','Nguồn: epoch_metrics.csv · Các giá trị validation ghi trong lần train Kaggle')
    pair(s,assets['precision'],assets['recall'],['Precision theo Epoch','Recall theo Epoch'])
    # 09
    s=slide('03 · Chỉ số','Detector: từng chỉ số mAP theo Epoch','Nguồn: epoch_metrics.csv · Vạch đứt: Best Epoch 23, đối chiếu checkpoint')
    pair(s,assets['map50'],assets['map95'],['mAP@0.50 theo Epoch','mAP@0.50:0.95 theo Epoch'])
    # 10
    s=slide('03 · Chỉ số','Results tổng hợp của YOLO','Nguồn: defect_report/training/results.png · Tạo lại bằng Ultralytics plot_results từ CSV thật','Không phải PNG gốc của phiên Kaggle. Đường nét đứt là đường làm mượt của Ultralytics; đường có điểm biểu diễn giá trị thực theo epoch.')
    image(s,REPORT/'training/results.png',.65,1.92,12.0,4.62)
    # 11
    s=slide('03 · Chỉ số','Validation: Confusion Matrix của Best Model','Nguồn: defect_report/validation/yolo/; training/best_model.json','Validation được tính lại trên CPU, batch 4, 495 ảnh; không huấn luyện lại. CM dùng confidence 0,25, IoU 0,45. Không thay chỉ số theo epoch hoặc kết quả Test đã lưu.')
    pair(s,REPORT/'validation/yolo/confusion_matrix.png',REPORT/'validation/yolo/confusion_matrix_normalized.png',['Validation · Confusion Matrix','Validation · Normalized'])
    text(s,'Best Epoch: 23 · Best Model: models/defect_model/best.pt · Xác minh bằng 7 chỉ số/loss trong checkpoint.',.8,6.38,11.7,.3,13,TEAL,True)
    # 12
    s=slide('04 · Kết quả','Test: bảng bốn chỉ số và số dự đoán đúng / sai / bỏ sót','Nguồn: defect_report/test/metrics.json; detection_counts.json','P/R tổng thể do Ultralytics tổng hợp, không đồng nhất với P/R tại threshold cố định. Các số TP/FP/FN đếm box theo matching class-aware, không đếm số chai.')
    rows=[]
    for label,key in [('Precision','metrics/precision(B)'),('Recall','metrics/recall(B)'),('mAP@0.50','metrics/mAP50(B)'),('mAP@0.50:0.95','metrics/mAP50-95(B)')]:
        rows.append([label,f'{metrics[key]*100:.2f}%'])
    table(s,['Chỉ số Ultralytics','Test · 492 ảnh'],rows,widths=[4.1,2.8],row_h=.7,size=19)
    card(s,8.0,2.08,4.35,3.7,'Số Bounding Box',f"TP: {counts['tp']} · dự đoán đúng\nFP: {counts['fp']} · nhầm / dư / lặp\nFN: {counts['fn']} · bỏ sót\nConfidence 0,60; matching IoU 0,50.")
    band(s,'Số liệu thăm dò; annotation thiếu có thể làm lệch FP/FN, Precision, Recall và AP.')
    # 13
    s=slide('04 · Kết quả','Test: AP của 5 lớp lỗi, tách riêng từng ngưỡng IoU','Nguồn: defect_report/test/per_class_ap.csv')
    pair(s,assets['ap50'],assets['ap95'],['AP@0.50 theo lớp','AP@0.50:0.95 theo lớp'])
    # 14
    s=slide('04 · Kết quả','Test: Confusion Matrix và Confusion Matrix Normalized','Nguồn: defect_report/test/ · Kết quả Test đã lưu, tách biệt với Validation')
    pair(s,REPORT/'test/confusion_matrix.png',REPORT/'test/confusion_matrix_normalized.png',['Test · Confusion Matrix','Test · Normalized'])
    # 15
    s=slide('04 · Kết quả','Test: Precision–Recall Curve và F1 Curve','Nguồn: defect_report/test/BoxPR_curve.png; BoxF1_curve.png')
    pair(s,REPORT/'test/BoxPR_curve.png',REPORT/'test/BoxF1_curve.png',['Precision–Recall Curve','F1 theo Confidence'])
    # 16
    s=slide('04 · Kết quả','Test: Precision và Recall theo Confidence','Nguồn: defect_report/test/BoxP_curve.png; BoxR_curve.png')
    pair(s,REPORT/'test/BoxP_curve.png',REPORT/'test/BoxR_curve.png',['Precision theo Confidence','Recall theo Confidence'])
    # 17–19 real test image examples, preserving the requested image content.
    records=json.loads((ROOT/'results/evaluation/defect_test/records.json').read_text())
    samples=json.loads((REPORT/'test/sample_predictions/provenance.json').read_text())
    lookup={r['image']:r for r in records}
    derived=pd.read_csv(ROOT/'datasets/prepared_v1/defect_manifest.csv')
    test_names=set(derived.loc[derived.split=='test','image'])
    assert all(r['image'] in test_names for r in records)
    evidence=[]
    chosen=[lookup[samples[i]['source_image']] for i in (0,1)]
    chosen.append(next(r for r in records if r['brand']=='ron88' and any(p['class_id']==4 and p['confidence']>=.6 for p in r['predictions']) and any(g['class_id']==4 for g in r['truth'])))
    s=slide('04 · Kết quả','Ảnh Test: ba thương hiệu, box + tên lớp + confidence','Nguồn: records.json; manifest Test dẫn xuất · Ngưỡng hiển thị 0,60','Prediction thật từ best.pt, không phải box GT vẽ thay. Tên đường dẫn gốc train/images không thay đổi việc ảnh thuộc Test dẫn xuất.')
    evidence+=design.result_panels(s,chosen,['LA VIE · LỖI NHÃN','COCA-COLA · NẮP LỎNG','RON 88 · TẠP CHẤT'],'metrics_test_brands')
    s=slide('04 · Kết quả','Ảnh Test: thiếu nước, thiếu nắp và nhiều vùng nghi lỗi','Nguồn: sample_predictions/provenance.json · Confidence 0,60','Box loose_cap 65,7% trên ảnh nhiều lỗi không có GT tương ứng; có thể là FP hoặc thiếu nhãn. Không mặc định mọi box hiển thị là dự đoán đúng.')
    evidence+=design.result_panels(s,[lookup[samples[i]['source_image']] for i in (8,5,3)],['THIẾU NƯỚC','THIẾU NẮP','NHIỀU VÙNG NGHI LỖI'],'metrics_test_defects')
    s=slide('04 · Kết quả','Ảnh Test dự đoán nhầm: confidence cao vẫn có thể sai','Nguồn: records.json; sample_predictions/provenance.json','Ảnh test_08_coca: GT no_cap, predicted loose_cap 0,9721. FP loose_cap và FN no_cap theo matching class-aware; cần kiểm tra ảnh và annotation trước khi xác định nguyên nhân.')
    wrong=lookup[samples[7]['source_image']]
    path,proof=design.prediction_image(wrong,'metrics_test_wrong');evidence.append(proof)
    image(s,path,.85,2.0,5.1,4.55)
    score=next(p['confidence'] for p in wrong['predictions'] if p['class_id']==0 and p['confidence']>=.6)
    card(s,6.35,2.1,5.95,1.85,'GT: no_cap',f'Dự đoán: loose_cap · {score:.1%}\nCó box, tên lớp và confidence; nhầm loại lỗi.',ORANGE)
    card(s,6.35,4.2,5.95,1.65,'Bài học từ kết quả','Phân tích FP/FN và rà soát nhãn; không xem confidence là xác suất dự đoán đúng.')
    text(s,'Cảm ơn thầy cô và các bạn đã lắng nghe',6.35,6.2,5.95,.38,16,TEAL,True,PP_ALIGN.CENTER)
    assert len(design.prs.slides)==19
    target=OUT/'Bottle_Inspection_Metrics_Results.pptx'
    design.prs.save(target)
    (OUT/'metrics_slide_sources.json').write_text(json.dumps(design.ledger,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'metrics_test_image_provenance.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    issues=render(target,target.with_suffix('.pdf'))
    (OUT/'metrics_layout_check.json').write_text(json.dumps(issues,ensure_ascii=False,indent=2),encoding='utf-8')
    print('SLIDES',len(design.prs.slides),'LAYOUT_ISSUES',len(issues))
    for issue in issues:print(json.dumps(issue,ensure_ascii=True))
    print(target)


if __name__=='__main__':main()
