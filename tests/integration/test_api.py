"""API contract fixtures only. Never imported in production."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from backend.app.main import app, load_models
from ml.contracts import Detection, Screen


class Boxes:
    def detect(self, image):
        return [Detection((10,20,130,195),.85), Detection((140,20,250,200),.7)]


class Screening:
    def screen(self,crops):
        assert all(c.image.size for c in crops)
        return [Screen("white_spot_indicators",.71,"acceptable") for _ in crops]


@pytest.fixture
def client():
    with TestClient(app) as c:
        app.state.models=dict(detection=Boxes(),classification=Screening())
        yield c


def photo(size=(260,260),fmt="PNG"):
    buf=BytesIO()
    Image.effect_noise(size,40).save(buf,format=fmt)
    return buf.getvalue()


def send(c,data=None,task='analyze',mime='image/png'):
    return c.post('/api/'+task,files={'file':('photo',photo() if data is None else data,mime)})


def test_workflow(client):
    result=send(client).json()
    assert result['total_prawns']==len(result['prawns'])==sum(result['summary'].values())==2
    assert result['summary']['white_spot_indicators']==2
    assert [p['id'] for p in result['prawns']]==[1,2]
    assert not send(client,task='count').json()['screening_performed']
    assert send(client,task='health-screen').json()['classification_confidence']==.71
    assert client.get('/openapi.json').status_code==200
    assert client.get('/api/samples').status_code==200


def test_unavailable(client,tmp_path):
    app.state.models['classification']=None
    assert send(client).json()['summary']['unable_to_assess']==2
    assert send(client,task='health-screen').status_code==503
    app.state.models=load_models(tmp_path)
    assert not client.get('/api/model-info').json()['detection']['available']
    assert send(client).status_code==503


def test_empty(client):
    app.state.models['detection'].detect=lambda image: []
    data=send(client).json()
    assert data['prawns']==[] and not sum(data['summary'].values())


def test_invalid(client):
    assert client.post('/api/analyze').status_code==422
    assert send(client,b'hello').status_code==422
    assert send(client,photo()[:120]).status_code==422
    assert send(client,photo(fmt="BMP"),mime='image/bmp').status_code==422
    assert send(client,mime="text/plain").status_code==415
    assert send(client,b'x'*(12*1024**2+1)).status_code==413
    assert send(client,photo((10001,20))).status_code==413
    assert send(client,photo((80,80))).status_code==422


def test_concurrency(client):
    with ThreadPoolExecutor(4) as pool:
        codes=list(pool.map(lambda _:send(client).status_code,range(6)))
    assert 200 in codes and set(codes)<={200,429}

