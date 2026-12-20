"""Detailed 19-slide defense deck with verified provenance, preprocessing and evidence-based commentary."""
import json
from pathlib import Path
import pandas as pd
from PIL import Image,ImageDraw,ImageFont
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.enum.text import PP_ALIGN
from scripts import build_presentation as d
from scripts.build_metrics_presentation import epoch_chart
from scripts.render_presentation import render

ROOT=d.ROOT; OUT=d.OUT; REPORT=ROOT/'results/defect_report'
slide,image,rect,table=d.slide,d.image,d.rect,d.table
NAVY,TEAL,PALE,GRAY,ORANGE=d.NAVY,d.TEAL,d.PALE,d.GRAY,d.ORANGE


def tx(s,value,x,y,w,h,size=17,color=NAVY,bold=False,align=None):
    box=d.text(s,value,x,y,w,h,size,color,bold,align)
    for p in box.text_frame.paragraphs:p.space_after=Pt(6)
    return box


def panel(s,x,y,w,h,heading,body,size=16,accent=TEAL):
    rect(s,x,y,w,h,PALE);rect(s,x,y,.045,h,accent)
    compact=h<2.25
    tx(s,heading,x+.16,y+.12,w-.32,.35 if compact else .55,17 if compact else 18,accent,True)
    tx(s,body,x+.16,y+(.58 if compact else .85),w-.32,h-(.65 if compact else .93),size)


def takeaway(s,title,body):
    panel(s,9.02,2.0,3.6,4.52,'Nhận xét',body,15)


def dual(s,left,right,labels):
    for x,path,label in zip((.7,4.87),(left,right),labels):
        tx(s,label,x,2.02,3.97,.37,16,TEAL,True)
        image(s,path,x,2.62,3.97,3.48)


def discussion(s,paragraph):
    s.notes_slide.notes_text_frame.text += '\n\nNhận xét và diễn giải khi thuyết trình:\n'+paragraph


def annotated_panel(s,record,x,heading,comment,name):
    rect(s,x,1.98,3.8,4.55,PALE)
    tx(s,heading,x+.13,2.1,3.5,.35,16,TEAL,True)
    path,evidence=d.prediction_image(record,name)
    image(s,path,x+.12,2.59,3.56,2.35)
    tx(s,comment,x+.15,5.14,3.5,1.18,14.3)
    return evidence


def ground_truth_crop(record,cls):
    from src.utils import DEFECTS,sha256
    source=ROOT.parent/'data'/record['image'];im=Image.open(source).convert('RGB')
    box=next(g['bbox'] for g in record['truth'] if g['class_id']==cls)
    x1,y1,x2,y2=box;bw,bh=x2-x1,y2-y1
    cw=min(im.width,max(256,round(bw*1.7)));ch=min(im.height,max(256,round(bh*1.7),round(bw*.7)))
    left=max(0,min(round((x1+x2-cw)/2),im.width-cw));top=max(0,min(round((y1+y2-ch)/2),im.height-ch))
    crop=im.crop((left,top,left+cw,top+ch));draw=ImageDraw.Draw(crop)
    draw.rectangle((x1-left,y1-top,x2-left,y2-top),outline='#F6A05D',width=max(3,round(min(cw,ch)*.012)))
    font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',max(16,round(min(cw,ch)*.045)))
    label='GT '+DEFECTS[cls];bounds=draw.textbbox((0,0),label,font=font)
    draw.rectangle((0,0,bounds[2]+12,bounds[3]+10),fill='#102B40');draw.text((6,3),label,font=font,fill='white')
    dest=d.ASSETS/f'v2_gt_{cls}.png';crop.save(dest)
    return dest,{'source_image':record['image'],'source_image_sha256':sha256(source),'class_id':cls,
                 'defect':DEFECTS[cls],'original_gt_bbox':box,'display_crop':[left,top,left+cw,top+ch],
                 'purpose':'GT illustration only; no training image or annotation modified'}


def main():
    d.prs=Presentation();d.prs.slide_width=Inches(13.333);d.prs.slide_height=Inches(7.5);d.ledger=[]
    OUT.mkdir(exist_ok=True);d.ASSETS.mkdir(exist_ok=True)
    h=pd.read_csv(REPORT/'training/epoch_metrics.csv')
    ap=pd.read_csv(REPORT/'test/per_class_ap.csv')
    manifest=pd.read_csv(ROOT/'results/data_audit/manifest.csv')
    best=json.loads((REPORT/'training/best_model.json').read_text());assert best['best_epoch']==23
    assets={}
    for key,title in [('box','Box Loss'),('cls','Classification Loss'),('dfl','DFL Loss')]:
        assets[key]=epoch_chart(h,'detail_'+key,title,[(f'train/{key}_loss','Train','#00897B'),(f'val/{key}_loss','Validation','#F6A05D')])
    for key,title,col in [('precision','Precision','metrics/precision(B)'),('recall','Recall','metrics/recall(B)'),('map50','mAP@0.50','metrics/mAP50(B)'),('map95','mAP@0.50:0.95','metrics/mAP50-95(B)')]:
        assets[key]=epoch_chart(h,'detail_'+key,title,[(col,title,'#00897B')],True,True)
    for key,col,title in [('ap50','mAP50','AP@0.50'),('ap95','mAP50_95','AP@0.50:0.95')]:
        def painter(fig,ax,col=col,title=title):
            bars=ax.bar(ap['class'],ap[col]*100,color='#00897B');ax.bar_label(bars,fmt='%.1f',padding=3)
            ax.set(title=title,ylabel='AP (%)',ylim=(0,108));ax.tick_params(axis='x',rotation=24);ax.grid(axis='y',alpha=.2)
        assets[key]=d.chart('detailed_'+key,painter,(6,4))
    # 1
    s=slide('Đồ án thị giác máy tính','')
    rect(s,7.6,0,5.74,6.8,'C4EBE5')
    tx(s,'Nhận diện thương hiệu\nvà kiểm định chất lượng\nchai nước đóng chai',.72,1.3,6.65,2.8,33,NAVY,True)
    tx(s,'Bài toán: ảnh một chai → thương hiệu + loại lỗi + vị trí lỗi.',.78,4.14,6.35,.8,20,TEAL,True)
    tx(s,'Kết hợp 3 nguồn dữ liệu, chuẩn hóa 5 lớp lỗi, huấn luyện hai model YOLO11 và phân tích dự đoán trên Test.',.78,5.12,6.35,.95,18)
    tx(s,'Tiền xử lý → Model → Chỉ số → Kết quả',.78,6.23,6.35,.34,15,TEAL,True)
    cover=ROOT.parent/'data'/manifest[(manifest.brand=='lavie')&(manifest.box_count>0)].iloc[0].image
    image(s,cover,7.9,1.2,5.02,4.92)
    discussion(s,'Mục tiêu là nghiên cứu khả năng dùng mô hình học chuyển giao cho nhận diện thương hiệu và phát hiện lỗi trực quan. Không xem phát hiện lỗi qua ảnh là chứng nhận toàn bộ chất lượng vật lý hay an toàn thực phẩm. Bài trình bày tập trung dữ liệu, thực nghiệm và ảnh kết quả; không trình bày lại phần hệ thống ứng dụng.')
    urls={'lavie':'https://universe.roboflow.com/datq-thanh/detect-deformed-water-bottles-sy25k/dataset/1','coca':'https://universe.roboflow.com/coca-cola-bottle/coca-cola-bottle','ron88':'https://www.kaggle.com/datasets/jihadakbr/water-bottle-defect-level-detection-dataset'}
    # 2 — corrected source platforms and linked references supplied by the project owner.
    s=slide('01 · Dữ liệu và tiền xử lý','Nguồn dữ liệu: 5.696 ảnh từ Roboflow và Kaggle','Số ảnh tính theo ba ZIP thực tế đã dùng; tên bộ trong bảng có liên kết đến trang nguồn.')
    names=['Detect Deformed Water Bottles – La Vie','Coca Cola Bottle','Water Bottle Defect Level Detection – Ron 88']
    table(s,['Bộ dữ liệu','Ảnh dùng','Nguồn','Đặc điểm gốc'],[
        [names[0],'3.333','Roboflow','Chai La Vie; có Polygon và Box'],
        [names[1],'863','Roboflow','4 nhóm lỗi và chai lý tưởng'],
        [names[2],'1.500','Kaggle','1.400 Ron 88 + 100 chai khác']],widths=[4.9,1.5,2.2,3.2],row_h=.61,size=14.2)
    for shape in s.shapes:
        if not shape.has_text_frame:continue
        for name,key in zip(names,('lavie','coca','ron88')):
            if shape.text==name:
                for p in shape.text_frame.paragraphs:
                    for run in p.runs:run.hyperlink.address=urls[key]
    for i,key in enumerate(('lavie','coca','ron88')):
        record=manifest[manifest.brand==key].iloc[0]
        image(s,ROOT.parent/'data'/record.image,.8+i*4,4.65,3.6,1.55)
        tx(s,['La Vie · 3.333 ảnh','Coca-Cola · 863 ảnh','Ron 88 + Other Brand · 1.500 ảnh'][i],.8+i*4,6.3,3.6,.3,13,TEAL,True,PP_ALIGN.CENTER)
    discussion(s,'Nguồn được cập nhật theo thông tin chính thức chủ đồ án cung cấp: La Vie và Coca-Cola từ Roboflow, Ron 88 từ Kaggle. URL La Vie: '+urls['lavie']+'; Coca: '+urls['coca']+'; Ron 88: '+urls['ron88']+'. Tổng 3.333+863+1.500=5.696 ảnh, tính theo snapshot ZIP đã dùng, không thay bằng tổng ảnh hiện tại trên web. Ảnh trong ZIP khớp SHA-256 với dữ liệu dự án. Metadata export La Vie và Coca lưu trong workspace thu-le-trang; đây không phải lý do để ghi nguồn tải là Kaggle. Chia gốc La Vie 2.537/530/266; Coca622/161/80; Ron có1.200 train/300 val, không có Test riêng. Các ảnh minh họa lấy trực tiếp từ dữ liệu, không tạo ảnh giả.')
    # 3 — separate image-level brand IDs, illustrated by real images.
    s=slide('01 · Dữ liệu và tiền xử lý','Bốn nhãn thương hiệu: nhãn cấp ảnh, không có Bounding Box','Nguồn: data/brands.yaml; data/*/brands; manifest.csv · ID thương hiệu độc lập với ID lỗi')
    for i,(brand,count) in enumerate([('lavie',3333),('coca',863),('ron88',1400),('other_brand',100)]):
        x=.7+i*3;rect(s,x,2.0,2.8,2.9,PALE)
        photo=ROOT.parent/'data'/manifest[manifest.brand==brand].iloc[0].image
        image(s,photo,x+.1,2.12,2.6,2.0)
        tx(s,f'ID {i} · {brand}',x+.1,4.27,2.6,.3,16,TEAL,True,PP_ALIGN.CENTER)
        tx(s,f'{count:,} ảnh'.replace(',','.'),x+.1,4.63,2.6,.25,13,NAVY,False,PP_ALIGN.CENTER)
    panel(s,.8,5.08,5.65,1.45,'Nhận xét','La Vie chiếm 58,5% dữ liệu; Other Brand chỉ 1,8%. Các lớp có số ảnh rất khác nhau, nên cần xem Macro F1 bên cạnh Accuracy.',14)
    panel(s,6.66,5.08,5.65,1.45,'Nhận xét','100 ảnh wrong_bottle của nguồn Ron 88 được tách thành other_brand. Đây là lớp đã học; unknown là trạng thái từ chối dự đoán.',14)
    discussion(s,'Lớp thương hiệu được gán cho toàn ảnh vì mỗi ảnh có một sản phẩm chính. Các ID 0 lavie,1 coca,2 ron88,3 other_brand thuộc brands.yaml; classifier khi chạy phải dùng model.names vì thứ tự index nội bộ của Ultralytics có thể khác bảng cấu hình. Bộ Ron 88 cung cấp 1.500 ảnh nhưng chỉ 1.400 thuộc brand ron88;100 wrong_bottle tạo other_brand. Vì vậy có ba nguồn dữ liệu và bốn lớp thương hiệu, không phải bốn nguồn. Các ảnh ở đây không vẽ box brand: nhãn ảnh khác nhãn phát hiện lỗi.')
    # 4 — ground-truth defect illustrations, not predictions, with an independent ID system.
    records=json.loads((ROOT/'results/evaluation/defect_test/records.json').read_text())
    from src.utils import DEFECTS
    s=slide('01 · Dữ liệu và tiền xử lý','Năm nhãn lỗi sau chuẩn hóa: mỗi lỗi có vị trí Bounding Box','Nguồn: data/data.yaml và annotation GT · Chỉ phóng vùng lỗi để minh họa, không crop ảnh huấn luyện')
    gt_evidence=[]
    descriptions=['Nắp lỏng hoặc chưa kín','Thiếu nắp ở cổ chai','Nhãn rách, hỏng hoặc thiếu','Mực nước thấp hơn chuẩn','Vùng có tạp chất']
    for cls in range(5):
        record=next(r for r in records if any(g['class_id']==cls for g in r['truth']))
        crop,proof=ground_truth_crop(record,cls);gt_evidence.append(proof)
        x=.7+cls*2.42;rect(s,x,2.0,2.25,3.98,PALE)
        tx(s,f'ID {cls}\n{DEFECTS[cls]}',x+.08,2.1,2.09,.65,14.5,TEAL,True,PP_ALIGN.CENTER)
        image(s,crop,x+.08,2.87,2.09,2.08)
        tx(s,descriptions[cls],x+.1,5.18,2.05,.65,14,NAVY,False,PP_ALIGN.CENTER)
    tx(s,'Ảnh trên minh họa nhãn thật (GT), không phải prediction và không có confidence. Ví dụ: brand ID 3 là other_brand, nhưng lỗi ID 3 là underfilled; hai hệ ID hoàn toàn độc lập.',.85,6.09,11.6,.57,14.5,TEAL,True)
    discussion(s,'Các minh họa được phóng vùng từ ảnh gốc, dùng tọa độ GT trong annotation chuẩn hóa; không dùng box dự đoán giả làm nhãn dữ liệu. Bản ảnh và TXT dùng cho train vẫn giữ nguyên. La Vie miss_label và Ron defect_label_damage cùng về label_defect; Coca cap_not_closed về loose_cap; low_liquid_level/defect_low_fill về underfilled; defect_debris về contamination. Box bottle hoặc Cola Bottle-Ideal là box toàn chai, không phải lỗi, nên không đưa vào năm lớp lỗi. Một ảnh có thể có nhiều box lỗi. Số0 trong bảng annotation của một brand không chứng minh lỗi không tồn tại.')
    # 5 — explicit seven-step preprocessing workflow supplied by the user, verified against artifacts.
    s=slide('01 · Dữ liệu và tiền xử lý','Quy trình xử lý: từ dữ liệu gốc đến nhãn và tập huấn luyện','Nguồn: ba ZIP gốc; YAML chuẩn hóa; data_audit; data_preparation; grouped_resplit')
    panel(s,.7,2.0,3.8,4.4,'1–2 · Thu thập, định dạng','Tải La Vie/Coca từ Roboflow, Ron 88 từ Kaggle.\nLa Vie/Coca có Polygon; Ron 88 có Box. Có 262 Polygon lỗi ở Coca đã được quy về hộp bao, rồi sang YOLO xc/yc/w/h chuẩn hóa.\nẢnh và nhãn gốc được giữ riêng; xử lý trên bản hợp nhất/dẫn xuất.',15.3)
    panel(s,4.72,2.0,3.8,4.4,'3–5 · Nhãn và hợp nhất','Hợp nhất các lỗi tương đương, đồng nhất ID 0–4.\nBổ sung brand cấp ảnh; tách 100 wrong_bottle thành other_brand.\nGhép ảnh và TXT đúng tên, không dùng box toàn chai làm box lỗi.\nKết quả: 5.696 ảnh, 4 brand và 5 lỗi; không tự thêm annotation còn thiếu.',15.3)
    panel(s,8.74,2.0,3.8,4.4,'6–7 · Kiểm tra, chia tập','Audit ảnh, class ID và box: chưa thấy lỗi định dạng. Kiểm tra hash/pHash để gom nhóm.\nLoại 94 ảnh review khỏi detector; nhãn rỗng không coi là negative đã xác nhận.\nĐã tạo bản chia nhóm 80/10/10, seed 42; Classifier có đủ 4 brand ở cả ba tập.',15.3)
    discussion(s,'Ảnh rỗng nhãn: La Vie 1.629; Coca 399; Ron 88 600; Other Brand 100. Tên good trong bộ gốc không thay thế xác minh coverage cho mục tiêu kiểm định sau hợp nhất. Dataset detector hiện chủ yếu positive-only và chưa có bằng chứng negative đầy đủ, vì vậy FP/FN hoặc AP vẫn có thể lệch. pHash không đủ để kết luận hai ảnh là trùng: chai có bố cục tương tự dễ bị ghép nhầm. Đã xác nhận 15.944 cặp pHash bằng kiểm tra tương đồng chặt, nhưng vẫn còn ứng viên chưa xác minh; không tuyên bố loại hoàn toàn rò rỉ.')
    # 6
    s=slide('01 · Dữ liệu và tiền xử lý','Chia tập và tiền xử lý riêng cho từng model','Nguồn: grouped_resplit; preparation_report.json; src/training.py; configs/training.yaml')
    table(s,['Tập dẫn xuất','Classifier · đủ 4 brand','Detector · ảnh có box'],[
        ['Train','4.558','1.981'],['Validation','569','495'],['Test','569','492']],widths=[2.6,4.6,4.6],row_h=.48,size=16)
    panel(s,.8,4.39,5.65,2.15,'Đầu vào và giữ nguyên annotation','Classifier: đệm vuông giữ toàn chai, resize 224 × 224. Detector: sao chép ảnh + nhãn, YOLO xử lý đầu vào 640 × 640. Không crop mất nắp.',15.3)
    panel(s,6.66,4.39,5.65,2.15,'Augmentation và tính tái lập','Chỉ train được tăng cường sáng/màu nhẹ (hsv_s=0,08; hsv_v=0,10). Không lật, xoay, mosaic hoặc mixup. Seed 42; không chọn ngưỡng bằng Test.',15.3)
    discussion(s,'Bản chia mới theo nhóm xấp xỉ 80/10/10, phân tầng thương hiệu. Classifier train/valid/test đều có đủ lavie, coca, ron88, other_brand. Test nguồn cũ chỉ có La Vie 266 và Coca 80 nên không phù hợp để đánh giá đủ bốn lớp; vì vậy dùng bản chia dẫn xuất và vẫn giữ nguyên dữ liệu gốc. Detector không có Other Brand vì không đủ nhãn lỗi. Không có cặp trùng đã xác nhận vắt qua split mới, nhưng còn 129.582 cặp ứng viên pHash chưa xác minh. Offline square_pad cho classifier giữ toàn chai; trainer thay transform crop mặc định để không bỏ vùng quan trọng. Detection giữ nguyên tọa độ nhãn sao chép, bộ nạp YOLO thực hiện resize/letterbox phù hợp. Implicit Albumentations bị vô hiệu hóa để tránh thay bản chất lỗi.')
    # 7
    s=slide('02 · Model','Thiết kế hai model và thiết lập huấn luyện','Nguồn: models/brand_model/best.json; defect_model/best.json; training.yaml')
    panel(s,.8,2.03,5.65,3.7,'Model 1 · YOLO11n-cls','Học chuyển giao, ảnh 224 × 224.\nĐầu ra: bốn tên brand và confidence; ảnh có một sản phẩm chính.\nĐã train 13 epoch. other_brand là lớp đã học; unknown là trạng thái từ chối, không phải lớp thứ năm.\nTest closed-set: Accuracy và Macro F1 = 100% trên 569 ảnh.',16.3)
    panel(s,6.66,2.03,5.65,3.7,'Model 2 · YOLO11n Detection','Học chuyển giao, ảnh 640 × 640; 5 lỗi.\nĐầu ra: nhiều box, loại lỗi và confidence.\nAdamW, lr0=0,001; batch 16, seed 42, patience 12.\nCấu hình tối đa 60 epoch; thực tế 35 epoch. Best Epoch 23 được đối chiếu với checkpoint.',16.3)
    tx(s,'Nhận xét: tách nhiệm vụ giúp tận dụng nhãn brand cấp ảnh và box lỗi. Confidence classifier không chứng minh đã phát hiện được mọi thương hiệu lạ.',.85,6.03,11.5,.65,17,TEAL,True)
    discussion(s,'Không huấn luyện một detector brand bằng nhãn cấp ảnh vì không có bounding box thương hiệu. Mô hình classification và detection dùng hai cấu trúc dữ liệu dẫn xuất khác nhau. ID lớp classifier theo model.names, không giả định trùng thứ tự brands.yaml. Hai best.pt là checkpoint thật từ lần train Kaggle; lịch sử train_results còn được lưu bên trong và đã xuất lại ra CSV, kèm SHA-256. Trường epoch của checkpoint sau strip là -1, không phải chưa huấn luyện. Không bịa Loss hoặc chạy lại train để vẽ biểu đồ. Với detector, bảy cột metric/loss trong checkpoint khớp duy nhất epoch 23.')
    # 8
    s=slide('03 · Chỉ số và nhận xét','Loss: học tốt trên Train, nhưng Validation chưa giảm tương ứng','Nguồn: defect_baseline/results.csv · 35 epoch thật, không train lại')
    for x,key in zip((.7,4.74,8.78),('box','cls','dfl')):image(s,assets[key],x,1.95,3.8,2.72)
    panel(s,.8,4.96,5.65,1.61,'Nhận xét','Sau 35 epoch, Train box loss giảm 1,264 → 0,283; cls giảm 2,116 → 0,224; DFL giảm 1,303 → 0,770. Mô hình khớp dữ liệu Train ngày càng tốt.',14.8)
    panel(s,6.66,4.96,5.65,1.61,'Nhận xét','Từ epoch 23 đến 35, Val box loss tăng 0,958 → 1,007; Val DFL tăng 1,030 → 1,102 dù Train loss giảm. Khả năng định vị trên Validation không cải thiện tương ứng.',14.8)
    discussion(s,'Box loss phản ánh thành phần định vị box; classification loss liên quan phân loại; DFL hỗ trợ hồi quy biên box. Chỉ so sánh Train với Validation trong cùng loại loss, không so trực tiếp trị số box loss và cls loss như cùng thang đo. Tại epoch 23, train/val box là 0,42126/0,9584; tại epoch 35 là 0,28308/1,00718. Val DFL tăng từ 1,03021 tại epoch 23 lên 1,10207 ở epoch 35. Đây là bằng chứng khoảng cách giữa hai tập lớn dần, phù hợp nguy cơ overfit nhưng chưa loại trừ ảnh hưởng nhãn thiếu, mẫu gần trùng hoặc khác biệt miền. Chưa có thí nghiệm ablation nên không nói augmentation đã cải thiện bao nhiêu.')
    # 9
    s=slide('03 · Chỉ số và nhận xét','Precision, Recall và mAP: chọn theo Validation, không theo Test','Nguồn: epoch_metrics.csv; best_model.json · Vạch đứt: Best Epoch 23')
    for x,y,key in [(.7,1.97,'precision'),(4.88,1.97,'recall'),(.7,4.25,'map50'),(4.88,4.25,'map95')]:image(s,assets[key],x,y,3.93,2.1)
    takeaway(s,'Nhận xét','Recall tăng từ 31,23% ở epoch đầu lên 93,70% tại epoch 23: mô hình tìm được nhiều lỗi hơn.\nPrecision còn dao động trong khoảng 86,54–97,67%, nên dự đoán dư chưa ổn định.\nmAP@50–95 đạt đỉnh 78,85% ở epoch 23 rồi còn 77,70% ở epoch 35. Vì vậy giữ Best Epoch 23 thay vì chọn epoch cuối.')
    discussion(s,'Bốn biểu đồ tách riêng để không lẫn precision với recall hoặc mAP@50 với mAP@50–95. Điểm theo epoch là validation ghi trong lần huấn luyện Kaggle. Tại epoch 23, checkpoint lưu precision 0,96661; recall 0,93704; mAP50 0,97648; mAP50–95 0,78852. Điểm mAP50–95 cuối là 0,77697, giảm khoảng 1,15 điểm phần trăm so với epoch 23. Best Epoch không phải lấy giá trị cao nhất trên Test. Khi vẽ vạch đứt ở epoch 23 trên từng đồ thị, không có nghĩa đó là đỉnh của mọi chỉ số riêng lẻ.')
    # 10
    s=slide('03 · Chỉ số và nhận xét','Results YOLO: nhìn đồng thời diễn biến học và tổng quát hóa','Nguồn: defect_report/training/results.png · Ultralytics plot_results từ CSV khôi phục')
    image(s,REPORT/'training/results.png',.7,2.02,8.0,4.3)
    takeaway(s,'Nhận xét','Các loss Train đều giảm rõ, trong khi Val box/DFL gần như chững rồi tăng nhẹ về cuối.\nmAP@50 quanh 97–98% sau giai đoạn đầu, nhưng mAP@50–95 chỉ quanh 77–79% và không tăng đều.\nMô hình nhận ra vùng lỗi khá tốt, song box chính xác chưa ổn định. Train loss nhỏ nhất ở cuối không đồng nghĩa model tốt nhất.')
    discussion(s,'PNG Results này được tạo lại bằng hàm plot_results của Ultralytics, dùng lịch sử thật 35 epoch lưu trong checkpoint; không phải PNG gốc tải từ Kaggle. Smoothing chỉ là công cụ đọc xu hướng, không được dùng thay số liệu gốc khi báo cáo Best Epoch hay so sánh model. Bảng full epoch_metrics.csv giữ đầy đủ 4 metric và 6 loss. Tất cả model deployment weights không đổi trong bước phục hồi và trực quan. Vì chưa có run so sánh không augmentation hoặc đa seed, các biểu đồ không chứng minh thuật toán hiện tại tối ưu hơn một cấu hình khác.')
    # 11
    s=slide('03 · Chỉ số và nhận xét','Validation: hiểu vị trí nhầm, dư và bỏ sót qua Confusion Matrix','Nguồn: defect_report/validation/ · 495 ảnh, 513 GT box; tính lại bằng best.pt')
    dual(s,REPORT/'validation/yolo/confusion_matrix.png',REPORT/'validation/yolo/confusion_matrix_normalized.png',['Số lượng box · Validation','Chuẩn hóa theo GT · Validation'])
    takeaway(s,'Nhận xét','500/513 GT box được ghép đúng lớp; có 13 GT bị bỏ sót, trong đó 9 là underfilled.\nCó 67 prediction không khớp GT, riêng no_cap chiếm 48. Vùng nắp là nhóm cần ưu tiên kiểm tra dự đoán dư và nhãn thiếu.\nSố liệu này thuộc Validation, confidence 0,25 và IoU 0,45; không gộp với số đếm Test ở ngưỡng khác.')
    discussion(s,'Hàng là lớp dự đoán, cột là GT. Cột background thể hiện prediction không được ghép với GT, hàng background thể hiện GT bị bỏ sót. Ma trận raw của validation: đường chéo các lỗi lần lượt 18, 138, 35, 294, 15; cột background lần lượt 2,48,2,15,0; hàng background 1,1,2,9,0. Chuẩn hóa theo cột GT giúp nhìn tỷ lệ theo lớp, không phải số lượng. Validation này được đánh giá lại bằng CPU, batch 4, img640; các metric có thể khác lịch sử Kaggle, vì vậy giữ riêng với lựa chọn Best Epoch và Test. Tất cả là thăm dò do annotation chưa đầy đủ.')
    # 12
    s=slide('04 · Kết quả và thảo luận','Test: điểm phát hiện cao, định vị chặt vẫn là phần cần cải thiện','Nguồn: defect_report/test/metrics.json; detection_counts.json; brand_test/metrics.json')
    table(s,['Chỉ số detector','492 ảnh Test'],[['Precision','96,02%'],['Recall','95,88%'],['mAP@50','97,86%'],['mAP@50–95','78,10%']],widths=[3.7,3.3],row_h=.56,size=18)
    panel(s,8.0,2.03,4.3,4.49,'Nhận xét','Theo GT hiện có, 493 box được dự đoán đúng; 28 prediction nhầm/dư và 18 GT bị bỏ sót.\nno_cap tạo 16/28 FP; underfilled chiếm 12/18 FN. Hai loại lỗi này cần được ưu tiên kiểm tra nhãn và bổ sung ảnh khó.\nCác số đếm dùng confidence 0,60, IoU 0,50. P/R trong bảng là tổng hợp Ultralytics ở operating point riêng, không tính trực tiếp từ 493/28/18.',15.5)
    tx(s,'Nhận xét: mAP@50–95 thấp hơn mAP@50 khoảng 19,76 điểm; chất lượng giảm khi yêu cầu box khớp chặt hơn. Classifier đạt 100% Accuracy/Macro F1 trên 569 ảnh known-brand, nhưng chưa được đánh giá trên brand chưa học.',.8,5.12,6.9,1.4,15.7,TEAL,True)
    discussion(s,'Precision cho biết phần dự đoán được xem là đúng theo bộ đánh giá; Recall phản ánh khả năng bao phủ GT; AP tổng hợp đường precision–recall ở một ngưỡng IoU, còn mAP50–95 yêu cầu nhiều mức IoU từ 0,50 đến 0,95. Khoảng cách giữa hai mAP là chỉ báo chất lượng box nhạy với điều kiện định vị, không tự xác định lỗi do nắp hay nhãn. 493/(493+28) không bằng Precision 96,02% vì số đếm vận hành dùng confidence0,60, IoU0,50 và báo cáo P/R tổng thể dùng chế độ tổng hợp riêng. FP/FN có thể chịu ảnh hưởng nhãn chưa đầy đủ. Không nhầm metric của classifier với detector.')
    # 13
    s=slide('04 · Kết quả và thảo luận','AP theo từng lớp: tạp chất cao, thiếu nắp và thiếu nước khó hơn','Nguồn: per_class_ap.csv; per_class_operating_metrics.csv')
    dual(s,assets['ap50'],assets['ap95'],['AP@0.50 · 5 lớp lỗi','AP@0.50:0.95 · 5 lớp lỗi'])
    takeaway(s,'Nhận xét','no_cap và underfilled có AP@50 gần 97%, nhưng AP@50–95 chỉ 64,56% và 65,89%: box nhạy với yêu cầu định vị chặt.\nloose_cap đạt 84,77%; label_defect đạt 75,77% ở AP@50–95.\nContamination cao nhất 99,50%, nhưng chỉ có 16 GT Test và nhãn ở Ron 88. Chưa đủ cơ sở nói lớp này dễ nhất ở mọi thương hiệu.')
    discussion(s,'Bảng AP bao gồm đủ năm lớp. Contamination có AP cao nhất nhưng chỉ 16 GT trên tập test, còn underfilled có 290 GT và no_cap có 140 GT. Vì kích thước mẫu và nguồn ảnh khác nhau, không nên kết luận chỉ dựa trên thứ hạng AP. Tạp chất chỉ quan sát annotation ở Ron 88 nên chưa chứng minh model phát hiện tạp chất trên La Vie/Coca. Loose_cap có 22 GT, label_defect43; mẫu nhỏ cũng có thể làm điểm dao động. Ưu tiên phân tích vùng lỗi nắp và mực nước, bổ sung trường hợp khó và xác minh nhãn trước khi thử đổi kiến trúc.')
    # 14
    s=slide('04 · Kết quả và thảo luận','Test Confusion Matrix: còn dự đoán dư và nhầm loại lỗi nắp','Nguồn: defect_report/test/confusion_matrix*.png · Test riêng với Validation')
    dual(s,REPORT/'test/confusion_matrix.png',REPORT/'test/confusion_matrix_normalized.png',['Confusion Matrix · Test','Normalized · Test'])
    takeaway(s,'Nhận xét','498/511 GT nằm trên đường chéo: no_cap đúng 136/140, underfilled đúng 282/290.\nCó 1 no_cap nhầm sang loose_cap và 1 underfilled nhầm sang no_cap.\n53 prediction no_cap không khớp GT; đường chéo đậm vẫn đi kèm dự đoán dư vùng nắp.\nCM dùng confidence 0,25, IoU 0,45; khác bảng TP/FP/FN ở ngưỡng 0,60.')
    discussion(s,'Hai ảnh là biểu đồ thật giữ từ lần đánh giá Test Kaggle trước, không dùng ảnh validation thay vào. Các ngưỡng của Confusion Matrix Ultralytics và matching vận hành được ghi riêng trong báo cáo đầy đủ. Hệ annotation chưa được xác minh hết nên một prediction không có GT khớp không đủ để khẳng định ảnh là âm tính chuẩn. Cần quay về ảnh sai và source annotation để xem box có hợp lý hay nhãn thiếu. Một ảnh có thể đóng góp nhiều ô do có nhiều lỗi; confusion matrix detector không phải ma trận đếm một nhãn cho mỗi ảnh như classifier.')
    # 15
    s=slide('04 · Kết quả và thảo luận','PR và F1: phân tích đánh đổi, không chọn lại threshold bằng Test','Nguồn: defect_report/test/BoxPR_curve.png; BoxF1_curve.png')
    dual(s,REPORT/'test/BoxPR_curve.png',REPORT/'test/BoxF1_curve.png',['Precision–Recall Curve · Test','F1 theo Confidence · Test'])
    takeaway(s,'Nhận xét','F1 tổng hợp đạt khoảng 0,96 tại confidence 0,676 trên Test; no_cap thấp hơn nhiều lớp ở phần lớn khoảng ngưỡng.\nKhi confidence tiến gần 1, F1 giảm mạnh: tăng ngưỡng quá cao làm mất dự đoán đúng và tăng bỏ sót.\nGiữ ngưỡng 0,60 đã khảo sát trên Validation; không dùng đỉnh F1 Test để chọn lại threshold.')
    discussion(s,'PR curve tổng hợp trade-off Precision–Recall khi thay confidence; mỗi đường thể hiện một lớp, kèm đường tổng hợp. Diện tích liên quan AP tại ngưỡng IoU được bộ đánh giá sử dụng. F1 là trung bình điều hòa của Precision và Recall; mức confidence cao thường loại prediction yếu nhưng có thể mất cả dự đoán đúng. Không dùng Test tối ưu tham số vì sẽ làm mất ý nghĩa đánh giá độc lập. Artifact hiện calibrated=false, provisional=true; các threshold brand0,25, defect0,60, review0,10 chỉ là khảo sát validation chưa đủ bằng chứng annotation và split.')
    # 16–17 annotated real images plus explicit observations per example.
    records=json.loads((ROOT/'results/evaluation/defect_test/records.json').read_text())
    samples=json.loads((REPORT/'test/sample_predictions/provenance.json').read_text())
    lookup={r['image']:r for r in records}
    evidence=[]
    chosen=[lookup[samples[i]['source_image']] for i in (0,1)]
    chosen.append(next(r for r in records if r['brand']=='ron88' and any(p['class_id']==4 and p['confidence']>=.6 for p in r['predictions']) and any(g['class_id']==4 for g in r['truth'])))
    s=slide('04 · Kết quả và thảo luận','Ảnh Test: ví dụ có dự đoán phù hợp với loại lỗi đã gán nhãn','Nguồn: records.json; manifest Test dẫn xuất · Box dự đoán thật, ngưỡng 0,60')
    comments=['label_defect 90,0%; GT: label_defect. Box chỉ vùng nhãn bị lỗi, không phải toàn chai.','loose_cap 98,2%; GT: loose_cap. Model tập trung vùng nắp trên ảnh Coca-Cola.','contamination 96,3%; GT: contamination. Mẫu Ron 88 thuận lợi; chưa chứng minh lớp này trên brand khác.']
    for i,(record,head,comment) in enumerate(zip(chosen,['LA VIE · LỖI NHÃN','COCA-COLA · NẮP LỎNG','RON 88 · TẠP CHẤT'],comments)):
        evidence.append(annotated_panel(s,record,.7+i*4,head,comment,f'detailed_test_good_{i}'))
    discussion(s,'Mọi box và confidence đều lấy từ records.json do model thật dự đoán trên Test dẫn xuất. Box nhãn gốc không được dùng giả làm prediction. Ảnh có tên đường dẫn train/images vì đó là vị trí dữ liệu gốc trước grouped resplit; đã đối chiếu membership Test dẫn xuất. Các hình là ví dụ minh họa theo chủ đích, không phải mẫu ngẫu nhiên để ước lượng accuracy. Không kết luận cả ảnh không còn lỗi khác chỉ từ một box đúng. Confidences 0,89975 và0,98245 được làm tròn khi hiển thị; JSON giữ số đầy đủ.')
    s=slide('04 · Kết quả và thảo luận','Ảnh Test khó: phát hiện nhiều vùng và nhầm giữa các lỗi nắp','Nguồn: sample_predictions/provenance.json; records.json · Prediction được giữ nguyên')
    chosen=[lookup[samples[i]['source_image']] for i in (5,3,7)]
    comments=['no_cap 77,8%; GT: no_cap. Ví dụ thiếu nắp được nhận diện dù confidence thấp hơn các mẫu trước.','underfilled 90,6% và loose_cap 65,7%. GT chỉ có underfilled; cần rà soát box nắp là FP hay nhãn thiếu.','GT: no_cap nhưng dự đoán loose_cap 97,2%. Theo matching class-aware tạo một FP và một FN; confidence cao vẫn có thể sai.']
    for i,(record,head,comment) in enumerate(zip(chosen,['THIẾU NẮP','HAI VÙNG NGHI LỖI','NHẦM LỚP DÙ SCORE CAO'],comments)):
        evidence.append(annotated_panel(s,record,.7+i*4,head,comment,f'detailed_test_hard_{i}'))
    discussion(s,'Phân tích sai cần tách ba tình huống: dự đoán đúng lớp, prediction không có GT tương ứng, và nhầm lớp rõ ràng so với annotation hiện tại. Ảnh đa lỗi Coca có GT underfilled nhưng model thêm loose_cap; do coverage chưa được xác minh, không tự khẳng định box nắp là lỗi thật hay false positive. Ảnh cuối có GT no_cap trong khi dự đoán loose_cap tạo FP/FN theo quy tắc class-aware ở ngưỡng công bố. Không chỉ từ hình/score mà kết luận nguyên nhân nằm ở dữ liệu hay model; cần kiểm tra annotation và nhiều mẫu cùng loại trước khi đề xuất sửa.')
    # 18
    s=slide('04 · Kết quả và thảo luận','Kết luận: đạt mục tiêu thực nghiệm, chưa đủ để khẳng định tổng quát','Nguồn: báo cáo Train/Test; metadata hai best.pt; source audit')
    panel(s,.7,2.02,3.8,4.4,'Đã thực hiện','Hợp nhất 3 nguồn thành 5.696 ảnh, bốn nhãn brand và năm lỗi chung.\nTạo dữ liệu dẫn xuất, giữ nguồn gốc và chia nhóm có seed.\nHuấn luyện hai YOLO11, phục hồi lịch sử thật, đánh giá riêng Train/Validation/Test và xem ảnh sai.',15.6)
    panel(s,4.72,2.02,3.8,4.4,'Kết quả chính','Classifier: Accuracy/Macro F1 100% trên 569 ảnh Test known-brand.\nDetector: Precision 96,02%; Recall 95,88%; mAP@50 97,86%; mAP@50–95 78,10%.\nBest Epoch 23; chưa thay đổi model để tối ưu theo Test.',15.6)
    panel(s,8.74,2.02,3.8,4.4,'Nhận xét','Nhiều ví dụ dự đoán đúng lớp và vùng lỗi; vẫn có box dư, bỏ sót và nhầm lỗi nắp.\nLoss Train giảm mạnh hơn Validation.\nĐiểm cao cần đọc cùng annotation, kích thước mẫu và nguồn ảnh; kết quả hiện chỉ là thăm dò.',15.6)
    discussion(s,'Câu trả lời cho mục tiêu đề tài là đã xây dựng được luồng dữ liệu và hai mô hình phục vụ nhận diện brand và phát hiện năm lỗi trên dữ liệu được cung cấp. Đây là kết quả của một bộ dữ liệu học thuật, chưa phải bằng chứng ứng dụng đại trà hoặc kiểm định mọi khía cạnh chất lượng. Kết luận mạnh nhất có thể bảo vệ là kết quả thực nghiệm có truy xuất nguồn, có phân biệt tập dữ liệu, có chỉ ra sai số và thiếu dữ liệu. Không kết luận cross-brand, unknown, augmentation tốt hơn hoặc cân bằng cải thiện vì các thí nghiệm tương ứng chưa hoàn tất.')
    # 19
    s=slide('04 · Kết quả và thảo luận','Hạn chế và hướng cải thiện theo thứ tự ưu tiên','Nguồn: annotation_coverage.yaml; split_summary.json; kế hoạch experiments')
    table(s,['Hạn chế có bằng chứng','Ảnh hưởng đến diễn giải','Việc cần làm tiếp'],[
        ['Annotation chưa đủ theo brand','FP/FN, AP có thể bị lệch','Rà soát đủ 5 lỗi, xác nhận negative trước khi đánh giá lại'],
        ['Còn ứng viên gần trùng qua split','Test có thể chưa hoàn toàn độc lập','Chia theo phiên chụp/đối tượng; xử lý các nhóm còn nghi ngờ'],
        ['Nguồn ảnh và lớp lỗi lệch nhau','Khó suy rộng contamination ngoài Ron 88','Thu thêm ảnh khác bối cảnh/brand; thí nghiệm cross-brand'],
        ['Unknown, ablation chưa hoàn tất','Chưa biết hiệu quả OOD/tăng cường/cân bằng','Leave-one-brand-out; so sánh cùng split và nhiều seed'],
        ['Chưa có xác minh triển khai thực tế','Chưa kết luận độ tin cậy ngoài bộ Test','Đánh giá trên lô ảnh độc lập; đo tốc độ và lỗi vận hành']],widths=[3.25,3.8,4.75],row_h=.64,size=14.3)
    tx(s,'Kết luận cuối: ưu tiên tăng độ tin cậy dữ liệu và tính độc lập đánh giá trước khi chỉ tăng độ phức tạp model.',.8,6.1,11.55,.62,17,TEAL,True)
    discussion(s,'Ưu tiên một là làm rõ coverage annotation: mỗi brand cần bằng chứng đã xét đủ năm lỗi, negative cần xác minh chứ không chỉ dựa vào file nhãn rỗng. Ưu tiên hai là tách phiên chụp và đối tượng vật lý để giảm rò rỉ gần trùng. Sau đó mới tiến hành thí nghiệm chéo brand với các lớp có annotation tương thích, unknown với brand được giữ hẳn ngoài train, và ablation augmentation/cân bằng trên cùng split qua nhiều seed. Các đề xuất này là kế hoạch, không phải kết quả đã có. Kết thúc trình bày bằng lời cảm ơn thầy cô và mời câu hỏi về nguồn dữ liệu, cách chia tập và cách đọc số liệu.')
    assert len(d.prs.slides)==19
    for page in d.prs.slides:
        for shape in page.shapes:
            if not shape.has_text_frame:continue
            for p in shape.text_frame.paragraphs:
                if p.font.size==Pt(28):p.font.size=Pt(26)
            if 'kaggle.com/datasets/jihadakbr/' in shape.text:
                for p in shape.text_frame.paragraphs:
                    for run in p.runs:run.hyperlink.address='https://www.kaggle.com/datasets/jihadakbr/water-bottle-defect-level-detection-dataset'
    target=OUT/'Bottle_Inspection_Detailed_V2.pptx';d.prs.save(target)
    (OUT/'detailed_slide_sources.json').write_text(json.dumps(d.ledger,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'detailed_image_provenance.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'detailed_v2_ground_truth_images.json').write_text(json.dumps(gt_evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    issues=render(target,target.with_suffix('.pdf'))
    (OUT/'detailed_layout_check.json').write_text(json.dumps(issues,ensure_ascii=False,indent=2),encoding='utf-8')
    print('SLIDES',len(d.prs.slides),'OVERFLOW',len(issues))
    for row in issues:print(json.dumps(row,ensure_ascii=True))
    print(target)


if __name__=='__main__':main()
