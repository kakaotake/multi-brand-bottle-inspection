"""Render this project's simple editable slide shapes to a PDF preview without Office automation."""
from pathlib import Path
import json
import pymupdf as fitz
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE, MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN

ROOT=Path(__file__).resolve().parents[1]


def render(source, destination):
    prs=Presentation(source)
    pdf=fitz.open()
    fonts={False:Path('C:/Windows/Fonts/arial.ttf'),True:Path('C:/Windows/Fonts/arialbd.ttf')}
    metrics={b:fitz.Font(fontfile=str(path)) for b,path in fonts.items()}
    overflow=[]
    for index,slide in enumerate(prs.slides,1):
        page=pdf.new_page(width=prs.slide_width/12700,height=prs.slide_height/12700)
        for bold,path in fonts.items():page.insert_font(fontname='ArialBold' if bold else 'Arial',fontfile=str(path))
        for shape in slide.shapes:
            box=fitz.Rect(shape.left/12700,shape.top/12700,(shape.left+shape.width)/12700,(shape.top+shape.height)/12700)
            if shape.shape_type==MSO_SHAPE_TYPE.PICTURE:
                page.insert_image(box,stream=shape.image.blob,keep_proportion=True)
                continue
            if shape.shape_type==MSO_SHAPE_TYPE.AUTO_SHAPE:
                try:fill=tuple(v/255 for v in shape.fill.fore_color.rgb)
                except (AttributeError,TypeError):fill=None
                if fill:
                    if shape.auto_shape_type==MSO_AUTO_SHAPE_TYPE.OVAL:page.draw_oval(box,color=None,fill=fill)
                    else:page.draw_rect(box,color=None,fill=fill)
            if not shape.has_text_frame:continue
            tf=shape.text_frame
            left=box.x0+tf.margin_left/12700
            right=box.x1-tf.margin_right/12700
            top=box.y0+tf.margin_top/12700
            for paragraph in tf.paragraphs:
                if not paragraph.text:continue
                bold=bool(paragraph.font.bold)
                size=paragraph.font.size.pt if paragraph.font.size else 18
                try:color=tuple(v/255 for v in paragraph.font.color.rgb)
                except (AttributeError,TypeError):color=(.06,.17,.25)
                font=metrics[bold]
                lines=[];line=''
                for word in paragraph.text.split():
                    trial=(line+' '+word).strip()
                    if line and font.text_length(trial,fontsize=size)>right-left:
                        lines.append(line);line=word
                    else:line=trial
                if line:lines.append(line)
                for line in lines:
                    width=font.text_length(line,fontsize=size)
                    x=left
                    if paragraph.alignment==PP_ALIGN.CENTER:x=left+(right-left-width)/2
                    elif paragraph.alignment==PP_ALIGN.RIGHT:x=right-width
                    baseline=top+size*.94
                    page.insert_text((x,baseline),line,fontsize=size,fontname='ArialBold' if bold else 'Arial',color=color)
                    top+=size*1.15
                if top>box.y1+.5:overflow.append({'slide':index,'text':paragraph.text,'overflow_pt':round(top-box.y1,2)})
                top+=paragraph.space_after.pt if paragraph.space_after else 0
    pdf.set_metadata({'title':'Bottle Inspection — Kết quả thực nghiệm','producer':'Preview rendered from editable PowerPoint shapes'})
    pdf.save(destination,garbage=4,deflate=True)
    pdf.close()
    return overflow


if __name__=='__main__':
    out=ROOT/'presentation'
    issues=render(out/'Bottle_Inspection.pptx',out/'Bottle_Inspection.pdf')
    (out/'preview_layout_check.json').write_text(json.dumps(issues,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PREVIEW_CREATED; paragraphs exceeding shape:',len(issues))
    for row in issues:print(json.dumps(row,ensure_ascii=True))
