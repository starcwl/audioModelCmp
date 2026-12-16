import sys
from pathlib import Path
import wave, json, csv, math, time
import numpy as np
import onnxruntime as ort
import sherpa_onnx as sh
from scipy.signal import resample_poly, lfilter
sys.path.insert(0,'models')
from whisper_features import compute_whisper_log_mel_features
SR=16000
H=512
def as_ms(n):return n*1000/SR
def wav(path,x):
    with wave.open(str(path),'wb') as fp:
        fp.setparams((1,2,SR,0,'NONE','not compressed'))
        fp.writeframes(np.round(np.clip(x,-1,.9999)*32768).astype('<i2').tobytes())
def tts():
    d=next(Path('models').glob('vits-piper-*'))
    v=sh.OfflineTtsVitsModelConfig(model=str(next(d.glob('*.onnx'))),lexicon=str(d/'lexicon.txt'),tokens=str(d/'tokens.txt'))
    return sh.OfflineTts(sh.OfflineTtsConfig(model=sh.OfflineTtsModelConfig(vits=v,num_threads=2),rule_fsts=','.join(str(d/f) for f in ['phone.fst','date.fst','number.fst'])))
pairs=[
('我想订一张','明天去上海的高铁票。'),
('麻烦帮我查一下','明天下午的天气。'),
('如果明天还下雨','那我们就改到周六。'),
('我刚才的意思是','不用取消原来的预约。'),
('把那份报告发给','负责项目的小王。'),
('请把闹钟设成','明天早上七点半。'),
('我的订单号是','三二八九零一。'),
('我想确认的问题是','现在还能不能退票。'),
('明天下午三点','我想改到四点半。'),
('就选第二个吧。','另外帮我问问能不能送货。'),
('谢谢。','对了，发票也开一下。'),
('好的。','我再补充一句。'),
]
short=['好的。','不用了。','可以。','是的。','再见。','谢谢。']
def make_audio():
    Path('audio').mkdir(exist_ok=True)
    model=tts()
    def synth(s):
        a=model.generate(s); d=math.gcd(a.sample_rate,SR)
        x=resample_poly(np.array(a.samples,np.float32),SR//d,a.sample_rate//d)
        # Anchor at last/first 10ms above -42 dB relative peak; preserve 20ms margin.
        h=160; e=np.max(np.abs(np.pad(x,(0,(-len(x))%h)).reshape(-1,h)),axis=1)
        active=np.flatnonzero(e>e.max()*10**(-42/20))
        x=x[max(0,(active[0]-2)*h):min(len(x),(active[-1]+3)*h)]
        return (.65*x/np.max(np.abs(x))).astype(np.float32)
    def silence(ms):return np.zeros(round(ms*SR/1000),np.float32)
    rng=np.random.default_rng(21752); manifest=[]
    def add(id,grp,phrase,target,a,pause=None):
        for noise in ('clean','pink_5dB'):
            x=a.copy()
            if noise!='clean':
                # pink-ish (one-pole colored noise), not a real noise recording
                z=lfilter([1],[1,-.94],rng.normal(size=len(a))).astype(np.float32)
                z/=np.sqrt(np.mean(z*z)); z*=np.sqrt(np.mean(target*target))/10**(.25); x+=z
            if np.max(np.abs(x))>.99: x*=.99/np.max(np.abs(x))
            file=f'audio/{id}_{noise}.wav';wav(file,x)
            end=len(a)-len(silence(2200))
            manifest.append(dict(id=id,group=grp,text=phrase,noise=noise,end_sample=end,pause_end=pause, file=file))
    for i,(s,t) in enumerate(pairs):
        p=synth(s); q=synth(t); lead=silence(320)
        for gap in (480,800,1200):
            xx=np.concatenate((lead,p,silence(gap),q,silence(2200)))
            add(f'p{i:02d}_{gap}', 'incomplete_pause' if i<9 else 'complete_clause_pause',s+' | '+t,np.r_[p,q],xx,len(lead)+len(p)+len(silence(gap)))
    for i,s in enumerate(short+[s+t for s,t in pairs[:9]]):
        p=synth(s); add(f'e{i:02d}','short_end' if i<6 else 'long_end',s,p,np.r_[silence(320),p,silence(2200)])
    Path('manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
def read(p):
    with wave.open(p,'rb') as f:return np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(np.float32)/32768
def ort_session(p):
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    return ort.InferenceSession(p,sess_options=opt,providers=['CPUExecutionProvider'])
def silero(s,x):
    state=np.zeros((2,1,128),np.float32);ctx=np.zeros(64,np.float32);out=[]
    for f in np.pad(x,(0,(-len(x))%H)).reshape(-1,H):
        y,state=s.run(None,{'input':np.r_[ctx,f][None,:],'sr':np.array(SR,np.int64),'state':state})
        ctx=f[-64:];out.append(y.item())
    return out
def smart(s,x):
    a=np.pad(x[-8*SR:],(max(0,8*SR-len(x)),0));f=compute_whisper_log_mel_features(a,do_normalize=True)
    return s.run(None,{'input_features':f[None,...]})[0].item()
def run():
    sv=ort_session('models/silero.onnx');sm=ort_session('models/smart.onnx')
    results=[];times=[];scores=[]
    for m in json.loads(Path('manifest.json').read_text()):
        x=read(m['file']); probs=silero(sv,x)
        ready=False;cons=0;gap=0;seen=False; events={}
        for i,p in enumerate(probs,1):
            ts=i*H
            cons=cons+1 if p>=.5 else 0
            if not seen and cons>=3:seen=True
            if not seen:continue
            if p>=.35:gap=0
            else:gap+=1
            for f in [7,16,25]:
                if gap>=f:events.setdefault(f'Silero_{f*32}ms',ts)
            if 'Smart_224ms' not in events and gap>=7 and (gap-7)%4==0:
                st=time.perf_counter(); prob=smart(sm,x[:ts]); times.append((time.perf_counter()-st)*1000)
                scores.append(dict(id=m['id'],noise=m['noise'],ts_ms=as_ms(ts),score=prob,compute_ms=round(times[-1],4)))
                if prob>.5:events['Smart_224ms']=ts
        for k in ['Silero_224ms','Silero_512ms','Silero_800ms','Smart_224ms']:
            ts=events.get(k)
            delay=None if ts is None else round(as_ms(ts-m['end_sample']),2)
            category='miss' if ts is None or delay>2000 else ('early' if delay < -64 else 'on_time')
            results.append(dict(**m,model=k,trigger_ms='' if ts is None else as_ms(ts),delay_ms='' if delay is None else delay,outcome=category))
    for f,data in [('results.csv',results),('smart_scores.csv',scores)]:
        with open(f,'w') as fp:
            w=csv.DictWriter(fp,fieldnames=data[0]);w.writeheader();w.writerows(data)
    print('SMART ms/call p50/p95, n:',np.percentile(times,[50,95]),len(times))
    for n in ('clean','pink_5dB'):
      for group in ('incomplete_pause','complete_clause_pause','short_end','long_end'):
        for k in ['Silero_224ms','Silero_512ms','Silero_800ms','Smart_224ms']:
          rr=[r for r in results if r['model']==k and r['noise']==n and r['group']==group]
          ok=[r['delay_ms'] for r in rr if r['outcome']=='on_time']
          print(n,group,k,len(rr),sum(r['outcome']=='early' for r in rr),sum(r['outcome']=='miss' for r in rr),np.percentile(ok,[50,95]).round(1).tolist() if ok else [])
if __name__=='__main__':
    if '--make' in sys.argv:make_audio()
    run()
