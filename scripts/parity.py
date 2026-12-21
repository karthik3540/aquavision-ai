"""Compare real Chrome benchmark output with Python on the same bundled photos."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from dataclasses import asdict
from PIL import Image
import numpy as np
from backend.app.main import load_models
from backend.app.pipeline import analyze


def summarize(models,report):
    engines=load_models(models)
    if not all(engines.values()):raise RuntimeError("Model check failed")
    rows=[]
    for item in report:
        path=Path(item['name'])
        if path.parent!=Path('samples'):raise ValueError("Use public samples only")
        result=item['result']
        tray='prawns' in result
        image=np.asarray(Image.open(path).convert('RGB'))
        py=analyze(image,engines,'analyze' if tray else 'health-screen',perf_counter())
        p=py.model_dump()['prawns'] if tray else [asdict(py)]
        b=result['prawns'] if tray else [result]
        boxes=[abs(a-c) for first,second in zip(p,b) for a,c in zip(first.get('bounding_box',[]),second.get('bounding_box',[]))]
        diffs=[abs(first[k]-second[k]) for first,second in zip(p,b)
               for k in ('classification_confidence','detection_confidence')
               if first.get(k) is not None and second.get(k) is not None]
        val=lambda records:[r['screening_category'] for r in records]
        rows.append(dict(sample=path.name,python=val(p),browser=val(b),
                         categories_match=val(p)==val(b),max_box_difference_px=max(boxes,default=None),
                         max_score_difference=max(diffs,default=None),warm_ms=round(item['medianWarm'],1),
                         first_ms=round(item['coldOrFirst'],1),js_heap=item.get('jsHeap')))
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('runs',type=Path)
    ap.add_argument('output',type=Path)
    a=ap.parse_args()
    table={}
    for version,path in [('v1',Path('models')),('v2',Path('candidates/v2'))]:
        for mode in ('canvas','cv'):
            key=version+'-'+mode
            table[key]=summarize(path,json.loads((a.runs/(key+'.json')).read_text()))
    a.output.write_text(json.dumps(table,indent=2))
    for key,rows in table.items():
        print(key,[(r['sample'],r['categories_match'],r['max_box_difference_px'],r['max_score_difference'],r['warm_ms']) for r in rows])

