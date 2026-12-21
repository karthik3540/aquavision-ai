import json
from pathlib import Path
import shutil
from typing import get_args

import numpy as np
from PIL import Image
import pytest

from backend.app.main import load_models
from ml.contracts import Category, Crop
from scripts.farm_eval import evaluate, load_csv
from scripts.data_v2.tray import prepare

ROOT=Path(__file__).resolve().parents[2]
V2=ROOT/'candidates/v2'


def test_candidate_contract_and_rotations():
    models=load_models(V2)
    d=models['detection']
    assert d.threshold==.35
    im=np.asarray(Image.open(ROOT/'samples/group.jpg').convert('RGB'))
    counts=[]
    for k in range(4):
        x=np.rot90(im,k)
        predictions=d.detect(x)
        counts.append(len(predictions))
        for pred in predictions:
            l,t,r,b=pred.bounding_box
            assert 0<=l<r<=x.shape[1] and 0<=t<b<=x.shape[0]
    assert len(set(counts))==1 and counts[0]>0
    c=models['classification']
    good=np.asarray(Image.open(ROOT/'samples/indicators.jpg').convert('RGB'))
    batch=c.screen([Crop(good),Crop(good[:30]),Crop(good,occlusion=.5),Crop(good)])
    assert batch[0].screening_category==batch[-1].screening_category
    assert batch[1].quality_status=='too_small' and batch[2].quality_status=='obstructed'
    for row in batch:
        assert row.screening_category in get_args(Category)
        assert row.classification_confidence is None or row.classification_confidence>=.85


def test_integrity(tmp_path):
    shutil.copy(V2/'manifest.json',tmp_path)
    (tmp_path/'detection').mkdir()
    (tmp_path/'detection/model.onnx').write_bytes(b'corrupt')
    assert not any(load_models(tmp_path).values())


def test_farm_count_only_and_boxes(tmp_path):
    images=tmp_path/'images'
    images.mkdir()
    (tmp_path/'boxes').mkdir()
    shutil.copy(ROOT/'samples/group.jpg',images)
    Image.new('RGB',(290,350),'gray').save(images/'empty.png')
    shutil.copy(ROOT/'samples/challenge.png',images)
    header='file,farm,session,split,count,phone,lighting,tray,tags,boxes\n'
    rows=['group.jpg,F1,A,test,3,phone,sun,mesh,wet,group.json',
          'empty.png,F1,B,test,0,phone,sun,mesh,wet,',
          'challenge.png,F1,C,test,1,phone,shade,light,blurred,']
    path=tmp_path/'annotations.csv'
    path.write_text(header+'\n'.join(rows))
    (tmp_path/'boxes/group.json').write_text(json.dumps([
        {'xyxy':[80,5,290,84],'category':'black_gill_indicators'},
        {'xyxy':[520,112,777,215]},{'xyxy':[1310,300,1380,350]}]))
    report=evaluate(tmp_path,tmp_path/'out',load_models(ROOT/'models'))
    assert report['counts']['images']==3 and report['detection']['images']==2
    assert report['images'][0]['missed'] and report['images'][0]['extra']
    assert (tmp_path/'out/overlay-0000.jpg').exists()
    assert report['by_group']['empty']['empty_false_positive_rate']==0
    path.write_text(header+'\n'.join(rows).replace('A,test','A,train'))
    with pytest.raises(ValueError,match='farm spans'):load_csv(tmp_path)
    path.write_text(header+'\n'.join(rows+rows))
    with pytest.raises(ValueError,match='Duplicate'):load_csv(tmp_path)


def test_class_mapping_requires_review(tmp_path):
    Image.new('RGB',(128,128)).save(tmp_path/'image.jpg')
    data=dict(images=[dict(id=1,width=128,height=128,file_name='image.jpg')],
              categories=[dict(id=0,name='entity')],
              annotations=[dict(image_id=1,category_id=0,bbox=[20,30,40,50])])
    (tmp_path/'_annotations.coco.json').write_text(json.dumps(data))
    assert prepare(tmp_path,tmp_path/'audit')[0][-1]=='entity'
    assert not list((tmp_path/'audit').glob('*.json'))
    assert prepare(tmp_path,tmp_path/'reviewed',['entity'])[0][-2]==1


def test_recorded_browser_comparison():
    report=json.loads((ROOT/'candidates/browser.json').read_text())
    for key in ('v1-canvas','v2-canvas','v1-cv','v2-cv'):
        assert len(report[key])==4
        for r in report[key]:
            assert r['categories_match']
            assert (r['max_box_difference_px'] or 0)<=2
            assert (r['max_score_difference'] or 0)<.025

