import json
from io import BytesIO
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from src.image_processor import decode_image, square_pad
from src.storage import InspectionStore, FRAME_COLUMNS
from src.video_processor import process_video


def fake_result():
    return {"inspection_id":"fixture-only", "created_at":"2026-01-01T00:00:00+00:00", "brand":"unknown", "brand_confidence":.4,
            "defect_count":0,"defects":[],"inspection_status":"REVIEW","inference_time_ms":1.,"reasons":["fixture"]}


def test_sqlite_idempotence_and_csv_schema(tmp_path):
    store=InspectionStore(tmp_path/"history.sqlite3")
    store.save(fake_result()); store.save(fake_result())
    data=store.history()
    assert len(data)==1
    assert set(FRAME_COLUMNS).issubset(data.columns)


def test_image_decode_color_and_full_extent():
    source=np.zeros((200,100,3),np.uint8)
    source[:10]=[255,0,0]; source[-10:]=[0,0,255]
    buffer=BytesIO(); Image.fromarray(source).save(buffer,format="PNG")
    image=decode_image(buffer.getvalue())
    assert image[0,0].tolist()==[0,0,255]
    padded=square_pad(image,224)
    assert padded.shape==(224,224,3)
    assert padded[0,112,2]>200 and padded[-1,112,0]>200


def test_video_outputs_all_frames_and_csv(tmp_path):
    source=tmp_path/"input.avi"
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*"MJPG"),5.,(160,160))
    assert writer.isOpened()
    for i in range(5): writer.write(np.full((160,160,3),80+i*10,np.uint8))
    writer.release()
    class FixturePipeline:
        def inspect(self,image,**kwargs): return fake_result()
    result=process_video(source,tmp_path/"output",FixturePipeline())
    csv=pd.read_csv(result["csv"])
    assert len(csv)==5 and csv.frame_id.tolist()==list(range(5))
    assert set(FRAME_COLUMNS).issubset(csv.columns)
    assert result["summary"]["frames"]==5
    assert result["video"].stat().st_size>0
    cap=cv2.VideoCapture(str(result["video"]))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==5
    cap.release()


def test_browser_camera_callback_and_save_queue():
    import av
    from src.camera_processor import CameraProcessor
    class FixturePipeline:
        def inspect(self,image,**kwargs): return fake_result()
    processor=CameraProcessor(FixturePipeline())
    processor.configure({"single_product_confirmed":True},save_enabled=True)
    output=processor.recv(av.VideoFrame.from_ndarray(np.full((160,160,3),120,np.uint8),format="bgr24"))
    assert output.width==160 and output.height==160
    rows=processor.drain()
    assert len(rows)==1 and rows[0]["camera_processing_fps"]>0
    assert processor.drain()==[]
