"""Build a 19-slide editable presentation: preprocessing, models, metrics and real test results."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'presentation'
ASSETS = OUT / 'assets'
NAVY, TEAL, MINT, ORANGE = '102B40', '00897B', '80D6C8', 'F6A05D'
BLUE, PALE, GRAY = '2E6895', 'EAF3F7', '567080'
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
ledger = []


def rect(s, x, y, w, h, color, kind=MSO_SHAPE.RECTANGLE):
    q = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    q.fill.solid(); q.fill.fore_color.rgb = RGBColor.from_string(color)
    q.line.fill.background()
    return q


def text(s, value, x, y, w, h, size=20, color=NAVY, bold=False, align=None):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(.02)
    tf.margin_top = tf.margin_bottom = Inches(.02)
    for i, line in enumerate(str(value).split('\n')):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.font.name = 'Arial'; p.font.size = Pt(size)
        p.font.bold = bold; p.font.color.rgb = RGBColor.from_string(color)
        p.space_after = Pt(9)
        if align is not None: p.alignment = align
    return box


def slide(section, title, source='', note=''):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, .12, 7.5, TEAL)
    rect(s, 12.02, -.65, 1.9, 1.9, MINT, MSO_SHAPE.OVAL)
    rect(s, 11.58, .83, .35, .35, ORANGE, MSO_SHAPE.OVAL)
    text(s, section.upper(), .67, .46, 10.7, .32, 13, TEAL, True)
    text(s, title, .67, 1.02, 11.4, .85, 28, NAVY, True)
    text(s, 'THỊ GIÁC MÁY TÍNH · KIỂM ĐỊNH CHAI ĐA THƯƠNG HIỆU', .67, 7.1, 10, .2, 8, GRAY)
    text(s, f'{len(prs.slides):02d}', 12.05, 7.05, .6, .3, 11, GRAY, align=PP_ALIGN.RIGHT)
    if source: text(s, source, .69, 6.76, 11.7, .26, 9, GRAY)
    s.notes_slide.notes_text_frame.text = f'{section} — {title}\n\nNguồn: {source}\n{note}'
    ledger.append({'slide':len(prs.slides),'section':section,'title':title,'source':source,'notes':note})
    return s


def image(s, path, x, y, w, h):
    with Image.open(path) as im: iw, ih = im.size
    scale = min(w/iw, h/ih)
    nw, nh = iw*scale, ih*scale
    s.shapes.add_picture(str(path), Inches(x+(w-nw)/2), Inches(y+(h-nh)/2), Inches(nw), Inches(nh))


def card(s, x, y, w, h, heading, body, accent=TEAL):
    rect(s,x,y,w,h,PALE); rect(s,x,y,.045,h,accent)
    text(s,heading,x+.18,y+.16,w-.35,.6,20,accent,True)
    text(s,body,x+.18,y+.91,w-.35,h-1,17)


def band(s, value, y=6.05, color=NAVY):
    rect(s,.69,y,11.85,.48,color)
    text(s,value,.86,y+.07,11.5,.34,13,'FFFFFF')


def table(s, headers, rows, x=.7, y=2.05, widths=None, row_h=.56, size=17):
    widths = widths or [11.8/len(headers)]*len(headers)
    for ri,row in enumerate([headers]+rows):
        xx=x
        for ci,value in enumerate(row):
            rect(s,xx,y+ri*row_h,widths[ci],row_h-.025,BLUE if ri==0 else (PALE if ri%2 else 'F6F8FA'))
            text(s,value,xx+.12,y+ri*row_h+.11,widths[ci]-.2,row_h-.13,size,'FFFFFF' if ri==0 else NAVY,ri==0)
            xx+=widths[ci]


def chart(name, painter, size=(10,4.4)):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=size); painter(fig,ax)
    fig.tight_layout(); path=ASSETS/(name+'.png'); fig.savefig(path,dpi=180,bbox_inches='tight');plt.close(fig)
    return path


def prediction_image(record, name):
    """Render recorded model boxes on the original test image; retain real scores/geometry."""
    from src.utils import DEFECTS, sha256
    original=ROOT.parent/'data'/record['image']
    im=Image.open(original).convert('RGB')
    scale=min(1,1600/max(im.size))
    if scale<1: im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
    draw=ImageDraw.Draw(im)
    font_size=max(22,round(im.height*.026))
    font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',font_size)
    for pred in record['predictions']:
        if pred['confidence']<.6:continue
        x1,y1,x2,y2=[round(v*scale) for v in pred['bbox']]
        label=f"{DEFECTS[pred['class_id']]} {pred['confidence']:.1%}"
        draw.rectangle((x1,y1,x2,y2),outline='#F6A05D',width=max(4,round(im.width*.005)))
        box=draw.textbbox((0,0),label,font=font);tw,th=box[2]-box[0],box[3]-box[1]
        tx=max(0,min(x1,im.width-tw-14));ty=max(0,y1-th-18)
        draw.rectangle((tx,ty,tx+tw+14,ty+th+14),fill='#102B40')
        draw.text((tx+7,ty+4-box[1]),label,fill='white',font=font)
    target=ASSETS/(name+'.png');im.save(target)
    return target,{'source_image':record['image'],'source_image_sha256':sha256(original),
                   'split':'derived_test','predictions':record['predictions'],'truth':record['truth'],
                   'confidence_threshold':.6,'rendered':target.name}


def result_panels(s, records, headings, prefix):
    from src.utils import DEFECTS
    evidence=[]
    for i,(record,heading) in enumerate(zip(records,headings)):
        x=.7+i*4
        rect(s,x,1.99,3.8,4.5,PALE)
        text(s,heading,x+.13,2.12,3.52,.42,17,TEAL,True)
        path,source=prediction_image(record,f'{prefix}_{i+1}')
        image(s,path,x+.1,2.64,3.6,3.08)
        caption=' · '.join(f"{DEFECTS[p['class_id']]} {p['confidence']:.1%}" for p in record['predictions'] if p['confidence']>=.6)
        text(s,caption,x+.14,5.93,3.5,.49,13,NAVY,True)
        evidence.append(source)
    return evidence


def main():
    OUT.mkdir(exist_ok=True);ASSETS.mkdir(exist_ok=True)
    manifest=pd.read_csv(ROOT/'results/data_audit/manifest.csv')
    b=pd.read_csv(ROOT/'results/training/brand_baseline/results.csv')
    d=pd.read_csv(ROOT/'results/training/defect_baseline/results.csv')
    bm=json.loads((ROOT/'results/evaluation/brand_test/metrics.json').read_text())
    dm=json.loads((ROOT/'results/evaluation/defect_test/metrics.json').read_text())
    ap=pd.read_csv(ROOT/'results/evaluation/defect_test/per_class_ap.csv')
    raw=ROOT.parent/'data'
    cover=raw/manifest[(manifest.brand=='lavie')&(manifest.box_count>0)].iloc[0].image
    # 01 — cover, visual family adapted from the supplied PDF.
    s=slide('Đồ án thị giác máy tính','')
    rect(s,7.45,0,5.88,6.75,'C4EBE5')
    text(s,'Nhận diện thương hiệu\nvà kiểm định chất lượng\nchai nước đóng chai',.72,1.45,6.65,2.8,34,NAVY,True)
    text(s,'YOLO11 · Transfer Learning · Đánh giá trên Test',.75,4.43,6.5,.5,18,TEAL,True)
    text(s,'Một sản phẩm chính trong mỗi ảnh hoặc khung hình\nDữ liệu thật · Trọng số đã huấn luyện · Báo cáo có giới hạn',.75,5.15,6.35,1.0,17)
    image(s,cover,7.8,1.15,4.95,4.85)
    text(s,'Ảnh thật từ bộ dữ liệu dự án',8.0,6.13,4.5,.3,11,GRAY)
    # 02 — agenda, exactly four requested sections.
    s=slide('Nội dung','Bốn phần của hệ thống kiểm định')
    for i,(head,body) in enumerate([
        ('01 · Tiền xử lý','Kiểm tra dữ liệu\nChia tập theo nhóm\nRà soát annotation'),
        ('02 · Model','YOLO11n-cls\nYOLO11n Detection\nTransfer Learning'),
        ('03 · Chỉ số','Loss theo epoch\nAccuracy, F1, mAP\nGiới hạn thực nghiệm'),
        ('04 · Kết quả','Ảnh Test thực tế\nBounding Box và tên lớp\nConfidence và lỗi dự đoán')]):
        card(s,.7+i*3,2.2,2.8,3.35,head,body,TEAL if i%2==0 else BLUE)
    band(s,'Mục tiêu: nhận diện thương hiệu, phát hiện lỗi và kiểm chứng kết quả trên dữ liệu Test.')
    # 03
    def counts(fig,ax):
        names=['La Vie','Coca-Cola','Ron 88','Other Brand'];vals=[3333,863,1400,100]
        bars=ax.barh(names[::-1],vals[::-1],color=['#B9CDD9','#2E6895','#00897B','#80D6C8'])
        ax.bar_label(bars,padding=5);ax.set_xlim(0,3800);ax.set_xlabel('Số ảnh');ax.grid(axis='x',alpha=.15)
    p=chart('brand_counts',counts)
    s=slide('01 · Tiền xử lý dữ liệu','5.696 ảnh, bốn lớp thương hiệu','Nguồn: results/data_audit/manifest.csv; data/data.yaml; data/brands.yaml')
    image(s,p,.8,2,7.6,3.95)
    card(s,8.75,2.12,3.65,3.9,'5 lớp lỗi','Nắp lỏng · Thiếu nắp\nLỗi/thiếu nhãn\nThiếu nước · Tạp chất')
    # 04
    s=slide('01 · Tiền xử lý dữ liệu','Kiểm tra trước khi đưa ảnh vào mô hình','Nguồn: results/data_audit/; src/data_audit.py; src/data_preparation.py')
    for i,(head,body) in enumerate([
        ('Kiểm tra cấu trúc','Đối chiếu YAML, ảnh, nhãn brand và YOLO Bounding Box.'),
        ('Kiểm tra chất lượng','Kiểm tra ảnh hỏng, nhãn thiếu, box sai; audit chưa phát hiện ảnh hỏng/box không hợp lệ.'),
        ('Kiểm tra trùng ảnh','Hash nội dung, pHash và xác minh tương đồng; giữ các nhóm đã xác nhận trong một split.')]):
        card(s,.7+i*4,2.05,3.8,3.65,head,body)
    band(s,'94 ảnh trong review list bị loại khỏi mọi tập detector; dữ liệu gốc và annotation được giữ nguyên.')
    # 05
    s=slide('01 · Tiền xử lý dữ liệu','Chia lại theo nhóm: 80% / 10% / 10%','Nguồn: results/resplit/split_summary.json; datasets/prepared_v1/*_manifest.csv')
    table(s,['Tập classifier','La Vie','Coca-Cola','Ron 88','Other','Tổng'],[
        ['Train','2.667','691','1.120','80','4.558'],['Validation','333','86','140','10','569'],['Test','333','86','140','10','569']],widths=[2.4,1.8,2.1,1.8,1.8,1.9])
    text(s,'Detector dùng tập đủ điều kiện hiện có: train 1.981 · validation 495 · test 492 ảnh.',.8,4.72,11.7,.55,19,TEAL,True)
    text(s,'Seed = 42. Ảnh cùng nhóm đã xác nhận không bị tách qua các tập. Còn 129.582 cặp ứng viên pHash qua split chưa xác minh; chưa thể khẳng định test hoàn toàn độc lập.',.8,5.45,11.5,.95,17)
    # 06
    s=slide('01 · Tiền xử lý dữ liệu','Nhãn lỗi mất cân bằng và chưa được xác minh đầy đủ','Nguồn: results/data_audit/boxes.csv; configs/annotation_coverage.yaml')
    table(s,['Thương hiệu','Nắp lỏng','Thiếu nắp','Lỗi nhãn','Thiếu nước','Tạp chất'],[
        ['La Vie','0','425','411','868','0'],['Coca-Cola','106','117','68','274','0'],['Ron 88','150','150','100','250','150']],widths=[2.5,1.8,1.85,1.8,2,1.85])
    text(s,'Đơn vị: số Bounding Box đã gán nhãn, không phải số sản phẩm. Một ảnh có thể chứa nhiều lỗi.',.8,4.65,11.7,.6,17)
    card(s,.8,5.32,11.6,1.1,'2.728 ảnh rỗng nhãn lỗi','',ORANGE)
    text(s,'Không mặc định ảnh rỗng nhãn là đạt chuẩn; số 0 không chứng minh lỗi không tồn tại.',1.05,5.96,11,.35,16)
    # 07
    s=slide('02 · Model','Hai mô hình xử lý hai nhiệm vụ riêng biệt','Nguồn: src/brand_classifier.py; src/defect_detector.py; src/inspection_pipeline.py')
    card(s,.85,2.8,2.3,1.7,'Ảnh đầu vào','Một sản phẩm chính')
    text(s,'→',3.25,3.24,.6,.6,30,TEAL,True)
    card(s,4.05,2.05,4.1,1.7,'YOLO11n-cls','Thương hiệu + confidence')
    card(s,4.05,4.1,4.1,1.7,'YOLO11n Detection','Nhiều lỗi + box + confidence')
    text(s,'→',8.4,3.24,.6,.6,30,TEAL,True)
    card(s,9.25,2.8,3.1,2.4,'Kết quả dự đoán','Brand và các loại lỗi\nBounding Box + confidence')
    # 08
    s=slide('02 · Model','Model 1: nhận diện bốn thương hiệu','Nguồn: models/brand_model/best.json; src/brand_classifier.py; training history')
    card(s,.8,2.12,5.6,3.65,'YOLO11n-cls · Transfer Learning','Đầu vào: toàn ảnh, kích thước 224 × 224\nBốn lớp: lavie, coca, ron88, other_brand\nĐã huấn luyện: 13 epoch thực tế')
    card(s,6.7,2.12,5.6,3.65,'Nhận diện và từ chối dự đoán','Đầu ra: tên brand + confidence\nother_brand: lớp được học\nunknown: trạng thái từ chối khi thiếu tin cậy')
    band(s,'Ngưỡng softmax chưa chứng minh khả năng phát hiện mọi thương hiệu lạ; cần thí nghiệm unknown riêng.')
    # 09
    s=slide('02 · Model','Model 2: phát hiện đồng thời nhiều lỗi','Nguồn: configs/training.yaml; models/defect_model/best.json; src/training.py')
    card(s,.8,2.12,5.6,3.65,'YOLO11n Detection','Đầu vào 640 × 640 · 5 lớp lỗi\nĐầu ra: loại lỗi, Bounding Box, confidence\nĐã huấn luyện: 35 epoch thực tế')
    card(s,6.7,2.12,5.6,3.65,'Thiết lập huấn luyện','AdamW · lr ban đầu 0,001 · batch 16\nSeed 42 · patience 12 · chỉ augment train\nBiến đổi sáng/màu nhẹ; giữ hình học chai')
    band(s,'Không lật ngược, không crop mất vùng nắp; không dùng test để chọn hyperparameter hoặc threshold.')
    # 10
    p=chart('brand_loss',lambda fig,ax: (ax.plot(b.epoch,b['train/loss'],label='Train',color='#00897B'),ax.plot(b.epoch,b['val/loss'],label='Validation',color='#F6A05D'),ax.set(xlabel='Epoch',ylabel='Loss'),ax.legend(),ax.grid(alpha=.2)))
    s=slide('03 · Chỉ số','Classifier: loss giảm trong 13 epoch','Nguồn: results/training/brand_baseline/results.csv; history_recovery.json','Lịch sử được xuất từ train_results trong checkpoint, không train lại. Accuracy validation top-1 là 1,0 ở cả 13 epoch; chưa đánh giá OOD.')
    image(s,p,.8,2,8.1,4.35)
    card(s,9.1,2.4,3.2,2.85,'Top-1 validation','100% tại cả 13 epoch.\nChỉ phản ánh bốn lớp đã học, chưa chứng minh unknown.')
    # 11
    history_root=ROOT/'results/training_visualization/20261208_230647_583807/training'
    s=slide('03 · Chỉ số','Detector: train loss giảm, validation có độ chênh','Nguồn: results/training/defect_baseline/results.csv; train_results trong best.pt')
    image(s,history_root/'run_02_defect_baseline/loss_curves.png',.65,2,12.05,3.45)
    text(s,'Box/DFL validation không giảm tương ứng với train. Đây là dấu hiệu cần kiểm tra khả năng tổng quát hóa, chất lượng nhãn và khác biệt nguồn; chưa đủ để xác định nguyên nhân.',.85,5.62,11.6,.85,18)
    # 12
    def metrics(fig,ax):
        for col,label,color in [('metrics/precision(B)','Precision','#2E6895'),('metrics/recall(B)','Recall','#00897B'),('metrics/mAP50(B)','mAP@50','#F6A05D'),('metrics/mAP50-95(B)','mAP@50–95','#102B40')]:
            ax.plot(d.epoch,d[col]*100,label=label,color=color)
        ax.set(xlabel='Epoch',ylabel='Validation (%)',ylim=(0,105));ax.legend(ncol=2);ax.grid(alpha=.2)
    p=chart('detector_validation',metrics)
    s=slide('03 · Chỉ số','Best Epoch 23: đã đối chiếu với checkpoint','Nguồn: results/training/defect_baseline/results.csv; results/defect_report/training/best_model.json','Best Epoch 23 được xác minh bằng 7 cột chỉ số/loss trong train_metrics của best.pt. mAP50–95 validation trong lịch sử khoảng 0,7885; không phải metric Test hoặc kết quả validation tính lại.')
    image(s,p,.75,1.95,9.0,4.55)
    card(s,9.9,2.6,2.5,2.6,'78,85%','mAP@50–95\nvalidation\nEpoch 23')
    # 13
    s=slide('03 · Chỉ số','Test thương hiệu: đúng 569 / 569 ảnh đã gán nhãn','Nguồn: results/evaluation/brand_test/metrics.json; confusion_matrix.png','Báo cáo closed-set, threshold 0,25 từ validation. Kết quả thăm dò do tính độc lập split và annotation còn cần rà soát.')
    image(s,ROOT/'results/evaluation/brand_test/confusion_matrix.png',.8,1.98,6.7,4.5)
    card(s,7.8,2.08,4.6,3.98,'Accuracy · Macro F1: 100%','Precision/Recall macro: 100%\nWeighted F1: 100%\nTest: La Vie 333 · Coca 86\nRon 88: 140 · Other Brand: 10')
    # 14
    def ap_plot(fig,ax):
        yy=np.arange(len(ap));ax.barh(yy-.17,ap.mAP50*100,.32,label='AP@50',color='#00897B');ax.barh(yy+.17,ap.mAP50_95*100,.32,label='AP@50–95',color='#2E6895')
        ax.set_yticks(yy,ap['class']);ax.invert_yaxis();ax.set_xlim(0,105);ax.set_xlabel('AP (%)');ax.legend(loc='lower right');ax.grid(axis='x',alpha=.15)
    p=chart('test_ap',ap_plot,(8.5,4.2))
    s=slide('03 · Chỉ số','Test phát hiện lỗi: mAP@50–95 = 78,10%','Nguồn: results/evaluation/defect_test/metrics.json; per_class_ap.csv','492 ảnh test; partial annotations. P/R tổng thể do Ultralytics báo cáo, không đồng nhất với P/R/F1 tại threshold cố định 0,60.')
    image(s,p,.78,2.05,8.0,4.45)
    for i,(label,value) in enumerate([('Precision','96,02%'),('Recall','95,88%'),('mAP@50','97,86%'),('mAP@50–95','78,10%')]):
        yy=2.05+i*1.03;rect(s,9.05,yy,3.25,.87,PALE);text(s,label,9.2,yy+.12,1.8,.38,14,GRAY);text(s,value,10.9,yy+.16,1.25,.4,20,TEAL,True)
    # 15
    s=slide('03 · Chỉ số','Giới hạn khi diễn giải chỉ số và ảnh dự đoán','Nguồn: configs/annotation_coverage.yaml; results/evaluation/validation_calibration/calibration.json')
    for i,(head,body) in enumerate([
        ('Annotation','Chưa có brand nào được xác nhận đủ cả 5 lỗi. Nhãn thiếu có thể làm lệch FP/FN và AP.'),
        ('Độc lập giữa các tập','Còn ứng viên gần trùng chưa xác minh. Accuracy cao chưa đủ chứng minh khả năng tổng quát hóa.'),
        ('Unknown và chéo brand','Chưa có kết quả hoàn chỉnh cho thương hiệu chưa học và các thí nghiệm cross-brand.')]):
        card(s,.7+i*4,2.05,3.8,3.65,head,body,ORANGE if i==0 else TEAL)
    band(s,'Kết quả thăm dò: annotation và tính độc lập giữa các tập còn cần rà soát; không chỉ nhìn vào confidence.')
    # 16
    from src.utils import DEFECTS
    records=json.loads((ROOT/'results/evaluation/defect_test/records.json').read_text())
    derived=pd.read_csv(ROOT/'datasets/prepared_v1/defect_manifest.csv')
    test_names=set(derived.loc[derived.split=='test','image'])
    assert all(r['image'] in test_names for r in records)
    samples=json.loads((ROOT/'results/defect_report/test/sample_predictions/provenance.json').read_text())
    lookup={r['image']:r for r in records}
    chosen=[lookup[samples[i]['source_image']] for i in (0,1)]
    chosen.append(next(r for r in records if r['brand']=='ron88' and any(p['class_id']==4 and p['confidence']>=.6 for p in r['predictions']) and any(g['class_id']==4 for g in r['truth'])))
    image_evidence=[]
    s=slide('04 · Kết quả','Ảnh Test: phát hiện lỗi trên ba thương hiệu','Nguồn: results/evaluation/defect_test/records.json; manifest Test dẫn xuất','Các box là prediction thật của best.pt, không phải GT vẽ thay. Ngưỡng hiển thị 0,60; ảnh thuộc Test dẫn xuất dù tên đường dẫn gốc có thể chứa train/images.')
    image_evidence+=result_panels(s,chosen,['LA VIE · LỖI NHÃN','COCA-COLA · NẮP LỎNG','RON 88 · TẠP CHẤT'],'test_brands')
    # 17
    s=slide('04 · Kết quả','Ảnh Test: thiếu nước, thiếu nắp và nhiều vùng nghi lỗi','Nguồn: results/defect_report/test/sample_predictions/provenance.json','Các dự đoán được giữ nguyên. Vùng loose_cap trong ảnh Coca-Cola nhiều lỗi không có GT tương ứng; có thể là FP hoặc annotation thiếu, cần rà soát.')
    chosen=[lookup[samples[i]['source_image']] for i in (8,5,3)]
    image_evidence+=result_panels(s,chosen,['THIẾU NƯỚC','THIẾU NẮP','NHIỀU VÙNG NGHI LỖI'],'test_defects')
    # 18
    s=slide('04 · Kết quả','Trường hợp dự đoán nhầm dù confidence cao','Nguồn: records.json; sample_predictions/provenance.json; per_class_operating_metrics.csv','Ảnh test_08_coca có GT no_cap nhưng prediction loose_cap khoảng 0,9721. Theo matching class-aware đây là FP cho loose_cap và FN cho no_cap. Không suy ra nguyên nhân chỉ từ confidence.')
    wrong=lookup[samples[7]['source_image']]
    path,source=prediction_image(wrong,'test_wrong_class');image_evidence.append(source)
    image(s,path,.85,2.0,5.1,4.6)
    confidence=next(p['confidence'] for p in wrong['predictions'] if p['class_id']==0 and p['confidence']>=.6)
    card(s,6.35,2.15,5.95,1.85,'Nhãn thật: no_cap',f'Dự đoán: loose_cap · {confidence:.1%}\nMô hình nhầm giữa hai loại lỗi vùng nắp.',ORANGE)
    card(s,6.35,4.25,5.95,1.85,'Cần đối chiếu ảnh và annotation','Không xem confidence như xác suất dự đoán đúng. Bổ sung phân tích FP/FN và rà soát nhãn trước khi kết luận nguyên nhân.')
    # 19 — concise closing, retaining the fourth section's results focus.
    s=slide('04 · Kết quả','Tổng kết kết quả và hướng cải thiện','Nguồn: results/defect_report/README.md; results/evaluation/brand_test/metrics.json')
    card(s,.8,2.12,5.6,2.85,'Kết quả thực nghiệm','Brand: Accuracy 100% trên 569 ảnh Test\nDetector: mAP@50–95 = 78,10%\nCó ảnh Test thật với box, lớp và confidence.')
    card(s,6.7,2.12,5.6,2.85,'Hướng cải thiện','Rà soát annotation và ảnh gần trùng\nPhân tích nhầm lớp, FP và FN\nĐánh giá unknown và chéo thương hiệu.')
    text(s,'Cảm ơn thầy cô và các bạn đã lắng nghe',.9,5.45,11.5,.6,25,NAVY,True,PP_ALIGN.CENTER)
    text(s,'Mời thầy cô và các bạn đặt câu hỏi',.9,6.13,11.5,.4,17,TEAL,False,PP_ALIGN.CENTER)
    assert len(prs.slides)==19
    target=OUT/'Bottle_Inspection.pptx';prs.save(target)
    (OUT/'slide_sources.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'test_image_provenance.json').write_text(json.dumps(image_evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    print(target)


if __name__=='__main__':main()
