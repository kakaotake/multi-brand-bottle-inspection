import pandas as pd
from scripts.build_defect_report import checkpoint_epoch


def history():
    return pd.DataFrame({'epoch':[1,2,3], 'metrics/precision(B)':[.8,.9,.95],
                         'metrics/recall(B)':[.7,.8,.9], 'metrics/mAP50(B)':[.75,.85,.95],
                         'metrics/mAP50-95(B)':[.5,.6,.7], 'val/box_loss':[1.,.8,.7]})


def test_best_epoch_matches_checkpoint_even_when_another_epoch_has_larger_map():
    frame=history()
    checkpoint=frame.iloc[1].drop('epoch').to_dict()
    best,candidates,columns=checkpoint_epoch(frame,checkpoint)
    assert best==2 and candidates==[2] and len(columns)==5


def test_ambiguous_checkpoint_match_is_not_reported_as_proven_best_epoch():
    frame=history()
    duplicate=frame.iloc[[1]].copy();duplicate['epoch']=4
    frame=pd.concat([frame,duplicate],ignore_index=True)
    best,candidates,_=checkpoint_epoch(frame,frame.iloc[1].drop('epoch').to_dict())
    assert best is None and candidates==[2,4]


def test_missing_checkpoint_evidence_does_not_fall_back_to_highest_map():
    best,candidates,_=checkpoint_epoch(history(),{'metrics/mAP50-95(B)':.7})
    assert best is None and candidates==[]
