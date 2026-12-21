import asyncio
from contextlib import asynccontextmanager
import hashlib
import importlib
import json
import logging
import os
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, UploadFile, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from ml.contracts import Screen
from .pipeline import MAX_BYTES, Analysis, analyze, decode

ROOT=Path(__file__).resolve().parents[2]
MODEL_DIR=Path(os.getenv("MODEL_DIR",ROOT/"models"))
log=logging.getLogger("uvicorn.error")


def load_models(folder):
    engines={}
    for key, cls in [('detection','Detector'),('classification','Classifier')]:
        engines[key]=None
        try:
            entry=json.loads((folder/'manifest.json').read_text())[key]
            path=folder/key/'model.onnx'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
                raise ValueError('Model checksum mismatch')
            module=importlib.import_module(f'ml.{key}.inference')
            engine=getattr(module,cls)(path)
            threshold=float(entry['threshold'])
            if not 0 < threshold <= 1:
                raise ValueError('Invalid threshold')
            if key == 'classification' and abs(engine.threshold-threshold) > 1e-6:
                raise ValueError('Classifier metadata mismatch')
            engine.threshold=threshold
            engine.revision=entry['version']
            engines[key]=engine
        except Exception as exc:
            log.warning('%s unavailable: %s',key,exc)
    return engines


@asynccontextmanager
async def lifespan(app):
    app.state.models=load_models(MODEL_DIR)
    app.state.slots=asyncio.Semaphore(2)
    yield


app=FastAPI(title="AquaVision AI",lifespan=lifespan)


@app.middleware("http")
async def limits(request:Request, call_next):
    if request.method!='POST':
        return await call_next(request)
    length=request.headers.get('content-length','')
    if not length.isdecimal() or len(length)>12:
        return JSONResponse({'detail':'Provide Content-Length.'},411)
    if int(length)>MAX_BYTES+65536:
        return JSONResponse({'detail':'Upload exceeds 12 MiB.'},413)
    if request.headers.get("sec-fetch-site")=="cross-site":
        return JSONResponse({'detail':'Use the same origin.'},403)
    if app.state.slots.locked():
        return JSONResponse({'detail':'Server busy. Retry shortly.'},429)
    async with app.state.slots:
        return await call_next(request)


@app.get('/health')
def health():
    return {'status':'ok'}


@app.get('/api/model-info')
def model_info():
    return {k:dict(available=m is not None,version=getattr(m,'revision',None))
            for k,m in app.state.models.items()}


@app.get('/api/samples')
def samples():
    return [dict(s,url='/'+s['url']) for s in json.loads((ROOT/'samples/index.json').read_text())]


async def process(file, task):
    start=perf_counter()
    try:
        data=await file.read(MAX_BYTES+1)
        image=await run_in_threadpool(decode,data,file.content_type)
        return await run_in_threadpool(analyze,image,app.state.models,task,start)
    except HTTPException:
        raise
    except Exception:
        log.exception('Processing error in %s',task)
        raise HTTPException(500,'Analysis failed. Retry with a clearer image.')
    finally:
        await file.close()


@app.post('/api/analyze',response_model=Analysis)
async def full(file:UploadFile):
    return await process(file,"analyze")


@app.post('/api/count',response_model=Analysis)
async def count(file:UploadFile):
    return await process(file,"count")


@app.post('/api/health-screen',response_model=Screen)
async def closeup(file:UploadFile):
    return await process(file,"health-screen")


app.mount('/samples',StaticFiles(directory=ROOT/'samples'))
if (ROOT/'frontend/dist/index.html').exists():
    app.mount('/',StaticFiles(directory=ROOT/'frontend/dist',html=True))

