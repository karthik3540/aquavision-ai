"""Read an authorized extracted COCO export locally. Human approval required for mappings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps


def prepare(root,out,approved=()):
    out.mkdir(parents=True,exist_ok=True)
    hashes={}
    records=[]
    files=sorted(root.rglob('_annotations.coco.json'))
    if not files:raise ValueError('Expected extracted COCO export')
    for part,file in enumerate(files):
        data=json.loads(file.read_text(encoding='utf-8'))
        classes={x['id']:x['name'] for x in data['categories']}
        if len(classes)!=len(data['categories']):raise ValueError('Duplicate category id')
        print(file.parent.name,classes)
        by_id={x['id']:[] for x in data['images']}
        for ann in data['annotations']:
            by_id[ann['image_id']].append(ann)
        for idx,info in enumerate(data['images']):
            path=(file.parent/info['file_name']).resolve()
            if not path.is_relative_to(file.parent.resolve()):raise ValueError('Unsafe image path')
            with Image.open(path) as image:
                if image.width*image.height>24_000_000:raise ValueError('Check size')
                im=ImageOps.exif_transpose(image).convert('RGB')
            w,h=im.size
            if (w,h)!=(info['width'],info['height']):raise ValueError('Coordinate mismatch')
            digest=hashlib.sha256(im.tobytes()).hexdigest()
            if digest in hashes:raise ValueError('Duplicate image, review '+str(path))
            hashes[digest]=str(path)
            overlay=ImageDraw.Draw(im)
            selected=[]
            unknown=set()
            for ann in by_id[info['id']]:
                name=classes[ann['category_id']]
                x,y,bw,bh=ann['bbox']
                if not(0<=x<x+bw<=w+.01 and 0<=y<y+bh<=h+.01):
                    raise ValueError('Bad box in '+str(path))
                box=[x,y,x+bw,y+bh]
                marked=name in approved and not ann.get('iscrowd')
                if marked:selected.append({'xyxy':box})
                elif name.lower()!='feed':unknown.add(name)
                color='lime' if marked else 'orange'
                overlay.rectangle(box,outline=color,width=2)
                overlay.text((x,y),name,fill=color)
            token=f'{part}-{idx:05}'
            im.thumbnail((1100,1100))
            im.save(out/(token+'.jpg'))
            if approved and not unknown:
                (out/(token+'.json')).write_text(json.dumps(selected))
            records.append([token,file.parent.name,info['file_name'],digest,
                            len(selected) if approved and not unknown else '',','.join(sorted(unknown))])
    with (out/'review.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['id','source_split','file','sha256','reviewed_class_count','unmapped'])
        writer.writerows(records)
    return records


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--reviewed-class',action='append',default=[])
    a=parser.parse_args()
    prepare(a.root,a.out,a.reviewed_class)

