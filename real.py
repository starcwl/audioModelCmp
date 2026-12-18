import argparse, csv, json, random, time, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from bench import *
from public_noise import decode, add_colored_noise
DATA='https://huggingface.co/datasets/ASLP-lab/Easy-Turn-Testset/resolve/'
API='https://huggingface.co/api/datasets/ASLP-lab/Easy-Turn-Testset'
p=Path('public')
rev='5812651dbab429b9a4fab293de7127bfb9a56650'
def select(per_label=48):
    rng=random.Random(21752)
    meta=[]
    for k,f in [('complete','complete_test.list'),('incomplete','incomplete_real_test.list')]:
        u=f'{DATA}{rev}/testset/{k}/{f}'
        r=requests.get(u,timeout=25);r.raise_for_status()
        dat=[json.loads(line) for line in r.text.splitlines() if line.strip()]
        dat=sorted((m for m in dat if m['lang']=='<CN>' and m['key'].startswith(k+'_real_')),key=lambda m:m['key'])
        for m in dat if per_label is None else rng.sample(dat,per_label):
            meta.append(dict(id=m['key'], speaker=m['speaker'], expected=k, url=f"{DATA}{rev}/testset/{m['wav'][2:]}",file=f"public/{m['key']}.wav"))
    return meta
def materialize(m):
    for i in range(3):
        try:
            r=requests.get(m['url'],timeout=25);r.raise_for_status()
            if not r.content.startswith(b'RIFF'):raise ValueError('Expected RIFF audio')
            Path(m['file']).write_bytes(r.content)
            m['sha256']=hashlib.sha256(r.content).hexdigest()
            break
        except Exception as e:
            if i==2:m['error']=str(e)
    return m
def prepare():
    p.mkdir(exist_ok=True)
    from input_manifest import verify
    try:
        verify("public_manifest.json",96)
        print("Reusing 96 verified public clips")
        return
    except (FileNotFoundError, ValueError, AssertionError, KeyError):
        pass
    with ThreadPoolExecutor(10) as pool:
        meta=list(pool.map(materialize,select()))
    failures=[x for x in meta if "error" in x]
    if failures: raise RuntimeError(f"Download incomplete: {failures[:3]}")
    temp=Path("public_manifest.tmp")
    temp.write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    temp.replace("public_manifest.json")
    verify("public_manifest.json",96)

def evaluate(noisy=False):
    from input_manifest import verify
    meta=verify("public_manifest.json",96)
    sm=ort_session("models/smart.onnx")
    out=[]
    for m in meta:
        x=decode(m['file'])
        noise_sha256=None
        if noisy: x,noise_sha256=add_colored_noise(x,m['id'])
        start=time.perf_counter()
        score=smart(sm,x)
        compute_ms=round((time.perf_counter()-start)*1000,2)
        row=dict(**m,score=score,prediction="complete" if score>.5 else "incomplete",compute_ms=compute_ms)
        if noisy: row.update(condition='pink_5dB',noise_sha256=noise_sha256)
        out.append(row)
    with open("public_noise_scores.csv" if noisy else "public_scores.csv","w") as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    for exp in ("complete","incomplete"):
        rows=[a for a in out if a["expected"]==exp]
        print(exp,len(rows),sum(a["prediction"]==exp for a in rows),len(set(a["speaker"] for a in rows)),flush=True)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--noise",action="store_true",help="Evaluate paired 5 dB colored-noise clips")
    args=parser.parse_args()
    if args.prepare: prepare()
    else: evaluate(args.noise)
