import csv, json, random, time, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from bench import *
DATA='https://huggingface.co/datasets/ASLP-lab/Easy-Turn-Testset/resolve/'
p=Path('public')
def pinned_hashes():
    return {name: sha for sha, name in (
        line.split() for line in Path(__file__).with_name("PUBLIC_SHA256.txt").read_text().splitlines()
    )}
def verify_pinned(manifest, expected):
    if {m["file"]: m["sha256"] for m in manifest} != expected:
        raise ValueError("Public audio does not match the pinned benchmark corpus")

rev='5812651dbab429b9a4fab293de7127bfb9a56650'
def select():
    rng=random.Random(21752)
    meta=[]
    for k,f in [('complete','complete_test.list'),('incomplete','incomplete_real_test.list')]:
        u=f'{DATA}{rev}/testset/{k}/{f}'
        r=requests.get(u,timeout=25);r.raise_for_status()
        dat=[json.loads(line) for line in r.text.splitlines() if line.strip()]
        dat=sorted((m for m in dat if m['lang']=='<CN>' and m['key'].startswith(k+'_real_')),key=lambda m:m['key'])
        for m in rng.sample(dat,48):
            meta.append(dict(id=m['key'], speaker=m['speaker'], expected=k, url=f"{DATA}{rev}/testset/{m['wav'][2:]}",file=f"public/{m['key']}.wav"))
    return meta
def materialize(m):
    for i in range(3):
        try:
            r=requests.get(m['url'],timeout=25);r.raise_for_status()
            if not r.content.startswith(b'RIFF'):raise ValueError('Expected RIFF audio')
            digest=hashlib.sha256(r.content).hexdigest()
            if digest != m['sha256']:
                raise ValueError(f"Public sample checksum mismatch: {m['id']}")
            Path(m['file']).write_bytes(r.content)
            break
        except Exception as e:
            if i==2:m['error']=str(e)
    return m
def decode(m):
    import subprocess
    s=subprocess.check_output(['ffmpeg','-v','error','-i',m['file'],'-ar','16000','-ac','1','-f','s16le','-'])
    return np.frombuffer(s,'<i2').astype(np.float32)/32768
def prepare():
    p.mkdir(exist_ok=True)
    from input_manifest import verify
    expected=pinned_hashes()
    try:
        verify_pinned(verify("public_manifest.json",96),expected)
        print("Reusing 96 verified public clips")
        return
    except (FileNotFoundError, ValueError, AssertionError, KeyError):
        pass
    selected = select()
    if {m["file"] for m in selected} != set(expected):
        raise ValueError("Public sample selection changed")
    for m in selected:
        m["sha256"] = expected[m["file"]]
    with ThreadPoolExecutor(10) as pool:
        meta=list(pool.map(materialize,selected))
    failures=[x for x in meta if "error" in x]
    if failures: raise RuntimeError(f"Download incomplete: {failures[:3]}")
    temp=Path("public_manifest.tmp")
    temp.write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    temp.replace("public_manifest.json")
    verify("public_manifest.json",96)

def evaluate():
    from input_manifest import verify
    meta=verify("public_manifest.json",96)
    verify_pinned(meta,pinned_hashes())
    sm=ort_session("models/smart.onnx")
    out=[]
    for m in meta:
        x=decode(m)
        start=time.perf_counter()
        score=smart(sm,x)
        compute_ms=round((time.perf_counter()-start)*1000,2)
        out.append(dict(**m,score=score,prediction="complete" if score>.5 else "incomplete",compute_ms=compute_ms))
    with open("public_scores.csv","w") as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    for exp in ("complete","incomplete"):
        rows=[a for a in out if a["expected"]==exp]
        print(exp,len(rows),sum(a["prediction"]==exp for a in rows),len(set(a["speaker"] for a in rows)),flush=True)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--prepare",action="store_true")
    if parser.parse_args().prepare: prepare()
    else: evaluate()
