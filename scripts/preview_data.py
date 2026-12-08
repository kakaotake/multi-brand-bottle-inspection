from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw
from src.utils import ROOT, load_config, resolve


def main():
    df=pd.read_csv(ROOT/"results/data_audit/manifest.csv")
    sample=df.groupby("brand").head(4)
    sheet=Image.new("RGB",(1000,1040),"white")
    draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(sample.itertuples()):
        with Image.open(resolve(load_config()["data_root"])/row.image) as image:
            thumb=image.convert("RGB")
            thumb.thumbnail((245,235))
        x,y=(i%4)*250,(i//4)*260
        sheet.paste(thumb,(x,y))
        draw.text((x,y+237),row.brand,fill="black")
    sheet.save(ROOT/"results/contact_sheet.jpg")

if __name__=="__main__": main()
