import csv,json
from pathlib import Path
from funasr_onnx import Fsmn_vad_online
from bench import read, as_ms
models = [Fsmn_vad_online('models/fsmn', device_id='-1', intra_op_num_threads=1,max_end_sil=ms) for ms in (512,800)]
out=[]
for e in json.loads(Path('manifest.json').read_text()):
    x=read(e['file'])
    for model,ms in zip(models,(512,800)):
        cache={}; ts=None; boundaries=[]
        for start in range(0,len(x)-640+1,640):
            seg=model(x[start:start+640],param_dict=cache)
            boundaries.extend(seg[0] if seg else [])
            if any(b>=0 for a,b in boundaries):
                ts=start+640; break
        delay=None if ts is None else as_ms(ts-e['end_sample'])
        out.append(dict(**e, model=f'FSMN_{ms}ms',trigger_ms='' if ts is None else as_ms(ts),delay_ms='' if delay is None else round(delay,2),outcome='miss' if delay is None or delay>2000 else ('early' if delay< -64 else 'on_time')))
with open('fsmn_results.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
