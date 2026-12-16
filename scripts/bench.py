#!/usr/bin/env python3
"""Audio model benchmark: VAD/endpointing, noise-robust ASR, CAM++ gate, Jev.

Usage: bench.py [all|vad|asr|sense|pvad|jev|turn|voxlock|report]
Writes results/*.json, results/logs/<model>.log, results/report.md.
All numbers in the report are generated from the JSON of the same run.
"""
import os, sys, time, json, subprocess, re, wave, platform, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if os.environ.get('AUDIO_PYLIBS'): sys.path.insert(0, os.environ['AUDIO_PYLIBS'])
import numpy as np
SR = 16000
MODELS, DATA, RESULTS = ROOT/'models', ROOT/'data', ROOT/'results'
LOGS = RESULTS/'logs'
REF = "and so my fellow americans ask not what your country can do for you ask what you can do for your country"
GT_SEGMENTS = [[1.0,5.0],[6.5,10.5]]

def log(name, text):
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS/f'{name}.log','a') as f: f.write(text+'\n')
    print(text, flush=True)

def load(p):
    r = subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-ar','16000','-ac','1','-f','f32le','-'])
    return np.frombuffer(r, dtype=np.float32).copy()

def speech():
    return load(DATA/'jfk.flac')

def pink(rng, n):
    w = rng.standard_normal(n); f = np.fft.rfft(w); fr = np.fft.rfftfreq(n,1/SR); fr[0]=fr[1]
    y = np.fft.irfft(f/np.sqrt(fr), n); return (y/np.sqrt(np.mean(y**2))).astype(np.float32)

def add_noise(rng, x, snr, kind='white', ref=None):
    if snr is None: return x.copy()
    n = rng.standard_normal(len(x)).astype(np.float32) if kind=='white' else pink(rng,len(x))
    ps = np.mean((ref if ref is not None else x)**2)
    return (x + n*np.sqrt(ps/(np.mean(n**2)*10**(snr/10)))).astype(np.float32)

def write_wav(path, x):
    with wave.open(str(path),'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x,-1,1)*32767).astype(np.int16).tobytes())

ASR_CONDS = [('clean',None,'white'),('white10',10,'white'),('white5',5,'white'),
             ('white0',0,'white'),('white-5',-5,'white'),('pink0',0,'pink')]

def gen_audio():
    DATA.mkdir(exist_ok=True)
    sp = speech(); rng = np.random.default_rng(7)
    for name,snr,kind in ASR_CONDS:
        p = DATA/f'asr_{name}.wav'
        if not p.exists(): write_wav(p, add_noise(rng, sp, snr, kind))
    for inp,out,filt in [('asr_white0','asr_white0_rnnoise','aresample=48000,arnndn=m=models/sh.rnnn,aresample=16000'),
                         ('asr_white0','asr_white0_afftdn','afftdn=nf=-25'),
                         ('asr_white-5','asr_white-5_rnnoise','aresample=48000,arnndn=m=models/sh.rnnn,aresample=16000')]:
        if not (DATA/f'{out}.wav').exists():
            r = subprocess.run(['ffmpeg','-y','-v','error','-i',str(DATA/f'{inp}.wav'),'-af',filt,'-ar','16000',str(DATA/f'{out}.wav')],cwd=ROOT,capture_output=True,text=True)
            if r.returncode: print(f'WARN enhance {out} failed: {r.stderr[:200]}')
    # Jev control clips
    if not (DATA/'noise_only.wav').exists():
        write_wav(DATA/'noise_only.wav', np.random.default_rng(1).standard_normal(4*SR).astype(np.float32)*0.1)
    if not (DATA/'silence.wav').exists():
        write_wav(DATA/'silence.wav', np.zeros(4*SR,np.float32))
    print('[data] test wavs ready in data/')

# ---------- VAD ----------
def build_timeline(snr,kind='white',babble=False,interf=None,level_db=-6,overlap=False):
    sp = speech(); seg1,seg2 = sp[:4*SR],sp[4*SR:8*SR]
    x = np.concatenate([np.zeros(SR,np.float32),seg1,np.zeros(int(1.5*SR),np.float32),seg2,np.zeros(SR,np.float32)])
    gt = np.zeros(len(x),bool); gt[SR:5*SR]=True; gt[int(6.5*SR):int(10.5*SR)]=True
    if babble:
        src = interf if interf is not None else sp[8*SR:]
        if overlap:
            it = np.tile(src,int(np.ceil(len(x)/len(src))))[:len(x)].copy()
        else:
            it = np.concatenate([src[:SR],np.zeros(4*SR,np.float32),src[SR:int(2.5*SR)],np.zeros(SR,np.float32)])
            it = np.pad(it,(0,max(0,len(x)-len(it))))[:len(x)]
        rms = np.sqrt(np.mean(seg1**2)); ir = np.sqrt(np.mean(it[it!=0]**2))
        x = x + it*(rms/ir)*10**(level_db/20)
    if snr is not None:
        rng = np.random.default_rng(42)
        x = add_noise(rng, x, snr, kind, ref=x[gt])
    return x.astype(np.float32), gt

def silero_probs(x):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(MODELS/'silero_vad.onnx'),providers=['CPUExecutionProvider'])
    state = np.zeros((2,1,128),np.float32); ctx = np.zeros(64,np.float32); probs=[]
    for i in range(0,len(x)-512,512):
        chunk = np.concatenate([ctx,x[i:i+512]])[None,:].astype(np.float32)
        out,state = sess.run(None,{'input':chunk,'state':state,'sr':np.array(SR,np.int64)})
        probs.append(float(out[0][0])); ctx = x[i+512-64:i+512]
    return np.array(probs), 512/SR

def webrtc_probs(x,mode=2):
    import webrtcvad
    v = webrtcvad.Vad(mode); pcm = (np.clip(x,-1,1)*32767).astype(np.int16); out=[]; step=int(0.03*SR)
    for i in range(0,len(pcm)-step,step): out.append(1.0 if v.is_speech(pcm[i:i+step].tobytes(),SR) else 0.0)
    return np.array(out),0.03

def ten_probs(x):
    import sherpa_onnx
    cfg = sherpa_onnx.VadModelConfig()
    cfg.ten_vad.model = str(MODELS/'ten-vad.onnx'); cfg.ten_vad.threshold=0.5
    cfg.ten_vad.min_silence_duration=0.0; cfg.ten_vad.min_speech_duration=0.0; cfg.sample_rate=SR
    vad = sherpa_onnx.VoiceActivityDetector(cfg,buffer_size_in_seconds=30)
    out=[]; win=256
    for i in range(0,len(x)-win,win):
        vad.accept_waveform(x[i:i+win]); out.append(1.0 if vad.is_speech_detected() else 0.0)
    return np.array(out),win/SR

def energy_probs(x):
    out=[]
    for i in range(0,len(x)-512,512):
        out.append(1.0 if np.sqrt(np.mean(x[i:i+512]**2))>0.02 else 0.0)
    return np.array(out),512/SR

def segments(pred,hop,merge_gap=0.3,min_dur=0.1):
    segs=[]; start=None
    for i,p in enumerate(pred):
        if p and start is None: start=i*hop
        if not p and start is not None: segs.append([start,i*hop]); start=None
    if start is not None: segs.append([start,len(pred)*hop])
    merged=[]
    for s in segs:
        if merged and s[0]-merged[-1][1]<=merge_gap: merged[-1][1]=s[1]
        else: merged.append(s[:])
    return [[round(a,2),round(b,2)] for a,b in merged if b-a>=min_dur]

def metrics(probs,hop,gt,thr=0.5):
    pred = probs>=thr
    centers = np.clip(((np.arange(len(pred))+0.5)*hop*SR).astype(int),0,len(gt)-1); g=gt[centers]
    tp=int(np.sum(pred&g)); fp=int(np.sum(pred&~g)); fn=int(np.sum(~pred&g))
    prec=tp/max(tp+fp,1); rec=tp/max(tp+fn,1); f1=2*prec*rec/max(prec+rec,1e-9)
    t=np.arange(len(pred))*hop
    on=t[(t>0.5)&(t<2)&pred]; off=t[(t>9)&pred]
    return dict(F1=round(f1,3),prec=round(prec,3),rec=round(rec,3),
        gap_fp_rate=round(float(np.mean(pred[~g])),3),
        onset_err_s=round(float(on[0]-1.0),3) if len(on) else None,
        offset_err_s=round(float(off[-1]+hop-10.5),3) if len(off) else None,
        detected_segments=segments(pred,hop), gt_segments=GT_SEGMENTS)

def run_vad():
    conds=[('clean',None,'white',False),('white10dB',10,'white',False),('white0dB',0,'white',False),
           ('pink0dB',0,'pink',False),('babble-6dB',None,'white',True)]
    models=[('SileroVAD',silero_probs),('TEN-VAD',ten_probs),('WebRTC-mode2',lambda x:webrtc_probs(x,2)),
            ('WebRTC-mode3',lambda x:webrtc_probs(x,3)),('EnergyBaseline',energy_probs)]
    results={}
    for cname,snr,kind,bab in conds:
        x,gt = build_timeline(snr,kind,bab); results[cname]={}
        for mname,fn in models:
            try:
                t0=time.time(); probs,hop=fn(x); dt=time.time()-t0
                m=metrics(probs,hop,gt); m['rtf']=round(dt/(len(x)/SR),4); m['proc_s']=round(dt,3)
            except Exception as e:
                m={'error':str(e)[:300]}
            results[cname][mname]=m
            log(mname, f'[vad] {cname} {mname} {json.dumps(m,ensure_ascii=False)}')
    RESULTS.mkdir(exist_ok=True)
    json.dump(results,open(RESULTS/'vad_results.json','w'),indent=1,ensure_ascii=False)
    return results

# ---------- ASR ----------
def wer(ref,hyp):
    r=ref.split(); h=re.sub(r'[^a-z ]','',hyp.lower()).split()
    d=np.zeros((len(r)+1,len(h)+1),int)
    for i in range(len(r)+1): d[i,0]=i
    for j in range(len(h)+1): d[0,j]=j
    for i in range(1,len(r)+1):
        for j in range(1,len(h)+1):
            d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+(r[i-1]!=h[j-1]))
    return round(float(d[len(r),len(h)]/len(r)),3)

def snr_vs_clean(x,sp):
    a,b=sp[:8*SR],x[:8*SR]
    corr=np.correlate(b-b.mean(),a-a.mean(),'full'); lag=int(np.argmax(corr)-(len(a)-1))
    if lag>0: xx,ss=x[lag:],sp[:len(x)-lag]
    else: xx,ss=x[:len(sp)+lag],sp[-lag:]
    n=min(len(xx),len(ss)); xx,ss=xx[:n],ss[:n]
    g=np.dot(xx,ss)/max(np.dot(xx,xx),1e-9); err=ss-g*xx
    return round(float(10*np.log10(np.mean(ss**2)/np.mean(err**2))),2)

def run_asr():
    gen_audio(); sp=speech()
    names=[c[0] for c in ASR_CONDS]+['white0_rnnoise','white0_afftdn','white-5_rnnoise']
    results={'reference_text':REF,'waveform_snr_db':{}}
    for n in ['white0','white0_rnnoise','white0_afftdn','white-5','white-5_rnnoise']:
        p=DATA/f'asr_{n}.wav'
        if p.exists(): results['waveform_snr_db'][n]=snr_vs_clean(load(p),sp)
    from faster_whisper import WhisperModel
    for size in ('tiny','base'):
        t0=time.time(); model=WhisperModel(str(MODELS/f'fw-{size}'),device='cpu',compute_type='int8')
        results[size]={'load_s':round(time.time()-t0,2)}
        for name in names:
            p=DATA/f'asr_{name}.wav'
            if not p.exists(): continue
            t0=time.time(); segs,info=model.transcribe(load(p),language='en',beam_size=1,vad_filter=False)
            text=' '.join(s.text for s in segs).strip(); dt=time.time()-t0
            results[size][name]={'wer':wer(REF,text),'rtf':round(dt/11,3),'seconds':round(dt,2),'text':text}
            log(f'faster-whisper-{size}', f'[asr] {name} WER={results[size][name]["wer"]} {dt:.2f}s text={text!r}')
        del model
    json.dump(results,open(RESULTS/'asr_results.json','w'),indent=1,ensure_ascii=False)
    return results

def sense_dir():
    d=sorted(MODELS.glob('sherpa-onnx-sense-voice*'))
    return d[0] if d else None

def run_sense():
    import sherpa_onnx
    d=sense_dir()
    if d is None: log('SenseVoice','[sense] SKIPPED: model dir not found, run make init'); return {}
    t0=time.time()
    rec=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(d/'model.int8.onnx'),tokens=str(d/'tokens.txt'),num_threads=4,use_itn=True)
    out={'load_s':round(time.time()-t0,2),'reference_text_en':REF}
    def run(x):
        s=rec.create_stream(); s.accept_waveform(SR,x); t=time.time(); rec.decode_stream(s)
        return s.result.text, time.time()-t
    for name in [c[0] for c in ASR_CONDS]+['white0_rnnoise','white0_afftdn']:
        p=DATA/f'asr_{name}.wav'
        if not p.exists(): continue
        text,dt=run(load(p)); out[name]={'wer':wer(REF,text),'rtf':round(dt/11,3),'seconds':round(dt,2),'text':text}
        log('SenseVoice', f'[sense] {name} WER={out[name]["wer"]} {dt:.2f}s text={text!r}')
    zh=load(d/'test_wavs'/'zh.wav'); rng=np.random.default_rng(3)
    for snr in (None,10,0):
        x=add_noise(rng,zh,snr) if snr is not None else zh.copy()
        text,dt=run(x.astype(np.float32))
        out[f'zh_{snr}']={'rtf':round(dt/(len(zh)/SR),3),'seconds':round(dt,2),'text':text}
        log('SenseVoice', f'[sense] zh snr={snr} {dt:.2f}s text={text!r}')
    json.dump(out,open(RESULTS/'sense_results.json','w'),indent=1,ensure_ascii=False)
    return out

# ---------- CAM++ gate ----------
def run_pvad():
    import sherpa_onnx
    d=sense_dir()
    if d is None or not (MODELS/'campplus.onnx').exists():
        log('CAM++-gate','[pvad] SKIPPED: campplus/sensevoice missing, run make init'); return {}
    sp=speech(); zh=load(d/'test_wavs'/'zh.wav'); en2=load(d/'test_wavs'/'en.wav')
    cfg=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(MODELS/'campplus.onnx'),num_threads=2)
    extractor=sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    def emb(x):
        s=extractor.create_stream(); s.accept_waveform(SR,x); s.input_finished()
        v=np.array(extractor.compute(s),dtype=np.float64); return v/np.linalg.norm(v)
    enroll=emb(sp[8*SR:11*SR])
    sanity={'jfk0-4':round(float(emb(sp[:4*SR])@enroll),3),'jfk4-8':round(float(emb(sp[4*SR:8*SR])@enroll),3),
            'zh0-4':round(float(emb(zh[:4*SR])@enroll),3),'en2_0-4':round(float(emb(en2[:4*SR])@enroll),3)}
    log('CAM++-gate', f'[pvad] enrollment=JFK[8:11] sanity_cosine={sanity}')
    conds={'A_original_same_speaker_-6dB':(None,-6,False),'B_diff_zh_-6dB':(zh,-6,False),
           'C_diff_en_-6dB':(en2,-6,False),'D_diff_zh_0dB':(zh,0,False),'E_overlap_zh_-6dB':(zh,-6,True)}
    out={'model':'3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx',
         'enrollment':'JFK speech[8:11] 3.0s','sanity_cosine_vs_enrollment':sanity,'conditions':{}}
    for cname,(interf,level,overlap) in conds.items():
        x,gt=build_timeline(None,babble=True,interf=interf,level_db=level,overlap=overlap)
        t0=time.time(); probs,hop=silero_probs(x); sil_dt=time.time()-t0
        base=metrics(probs,hop,gt); base['rtf']=round(sil_dt/(len(x)/SR),4)
        entry={'silero_only':base,'windows':{}}
        log('CAM++-gate', f'[pvad] {cname} silero_only gap_fp={base["gap_fp_rate"]} rec={base["rec"]} F1={base["F1"]} segments={base["detected_segments"]}')
        for win_s in (0.75,1.0,1.5,2.0):
            ends=[]; cos=[]; t_emb=0.0; t=0.25
            while t<=len(x)/SR+1e-9:
                a=max(0,int((t-win_s)*SR)); b=int(t*SR); tt=time.time()
                cos.append(float(emb(x[a:b])@enroll)); t_emb+=time.time()-tt; ends.append(t); t+=0.25
            ends=np.array(ends); cos=np.array(cos)
            frame_t=(np.arange(len(probs))+0.5)*hop
            idx=np.clip(np.searchsorted(ends,frame_t),0,len(cos)-1)
            frame_cos=cos[idx]
            centers=np.clip(((np.arange(len(probs))+0.5)*hop*SR).astype(int),0,len(gt)-1); g=gt[centers]
            ths={}
            for thr in (0.2,0.3,0.4,0.5,0.6):
                pred=(probs>=0.5)&(frame_cos>=thr)
                tp=int(np.sum(pred&g)); fp=int(np.sum(pred&~g)); fn=int(np.sum(~pred&g))
                prec=tp/max(tp+fp,1); rec=tp/max(tp+fn,1)
                ths[str(thr)]={'F1':round(2*prec*rec/max(prec+rec,1e-9),3),'prec':round(prec,3),
                               'rec':round(rec,3),'gap_fp_rate':round(float(np.mean(pred[~g])),3),
                               'detected_segments':segments(pred,hop)}
            entry['windows'][str(win_s)]={'emb_ms_per_window':round(t_emb/len(cos)*1000,1),
                'rtf_total':round((sil_dt+t_emb)/(len(x)/SR),4),
                'cos_target_mean':round(float(np.mean(frame_cos[g])),3),
                'cos_gap_mean':round(float(np.mean(frame_cos[~g])),3),'thresholds':ths}
            log('CAM++-gate', f'[pvad] {cname} win={win_s}s cos_target={entry["windows"][str(win_s)]["cos_target_mean"]} cos_gap={entry["windows"][str(win_s)]["cos_gap_mean"]} thr0.3={ths["0.3"]}')
        out['conditions'][cname]=entry
    json.dump(out,open(RESULTS/'pvad_results.json','w'),indent=1,ensure_ascii=False)
    return out

# ---------- Jev ----------
def run_jev():
    repo=MODELS/'jev-repo'; ckpt=repo/'checkpoints'/'jev-tiny'
    if not ckpt.exists():
        msg='[jev] SKIPPED: weights not present (CC BY-NC-SA-4.0 non-commercial, ~1.85GB). Run WITH_JEV=1 make init and place Tiny weights per upstream README.'
        log('Qwen-Audio-Jev-Tiny',msg)
        out={'status':'skipped','reason':msg}
        json.dump(out,open(RESULTS/'jev_results.json','w'),indent=1,ensure_ascii=False); return out
    sys.path.insert(0,str(repo/'src'))
    from qwen_audio_jev import JevModel
    m=JevModel(checkpoint=str(ckpt),gpus=0)
    cases=[('speech_clean','asr_clean.wav'),('speech_white10','asr_white10.wav'),('speech_white0','asr_white0.wav'),
           ('speech_white-5','asr_white-5.wav'),('speech_pink0','asr_pink0.wav'),
           ('noise_only','noise_only.wav'),('silence','silence.wav')]
    out={'model':'Qwen-Audio-3.1-Jev-Tiny','device':'CPU','cases':[]}
    for qid,audio in cases:
        t=time.time()
        r=m.predict(audio=[str(DATA/audio)],question='Is there human speech in this audio?',task='noul',
                    criteria={'true':'Yes.','false':'No.'},question_id=qid)
        rec={'case':qid,'audio':audio,'seconds':round(time.time()-t,2),'result':r}
        out['cases'].append(rec); log('Qwen-Audio-Jev-Tiny',f'[jev] {qid} {rec["seconds"]}s {json.dumps(r)[:300]}')
    json.dump(out,open(RESULTS/'jev_results.json','w'),indent=1,ensure_ascii=False,default=str)
    return out


# ---------- Smart Turn (semantic endpointing, ONNX) ----------
def run_turn():
    """Smart Turn v3.2 CPU: P(turn complete) on <=8s 16kHz audio. Not a VAD:
    call it at VAD-detected silence after a speech turn (silence/noise alone
    also score high, shown as caveat cases)."""
    import onnxruntime as ort
    from faster_whisper.feature_extractor import FeatureExtractor
    mp = MODELS/'smart-turn-v3.2-cpu.onnx'
    if not mp.exists():
        msg='[turn] SKIPPED: smart-turn-v3.2-cpu.onnx not present, run make init'
        log('SmartTurn-v3.2',msg)
        out={'status':'skipped','reason':msg}
        json.dump(out,open(RESULTS/'turn_results.json','w'),indent=1,ensure_ascii=False); return out
    t0=time.time(); sess=ort.InferenceSession(str(mp),providers=['CPUExecutionProvider'])
    fe=FeatureExtractor(); load_s=round(time.time()-t0,3)
    def predict(x):
        x=np.asarray(x,dtype=np.float32)[-8*SR:]
        if len(x)<8*SR: x=np.concatenate([np.zeros(8*SR-len(x),np.float32),x])
        t=time.time(); mel=fe(x)[:, :800]  # (80,800) whisper log-mel (drop pad frame)
        mel=(mel-mel.mean())/(mel.std()+1e-5)
        out=sess.run(None,{'input_features':mel[None].astype(np.float32)})[0]
        return float(np.ravel(out)[0]), round((time.time()-t)*1000,1)
    sp=speech(); d=sense_dir(); zh=load(d/'test_wavs'/'zh.wav') if d else None
    cases=[('en_complete_last8s',sp[-8*SR:],'complete'),
           ('en_truncated_first4s',sp[:4*SR],'incomplete'),
           ('en_truncated_first8s',sp[:8*SR],'incomplete')]
    for name in ('white10','white0','pink0'):
        p=DATA/f'asr_{name}.wav'
        if p.exists(): cases.append((f'en_complete_{name}_last8s',load(p)[-8*SR:],'complete'))
    if zh is not None:
        cases += [('zh_complete',zh,'complete'),('zh_truncated_first2s',zh[:2*SR],'incomplete')]
    for name in ('silence','noise_only'):
        p=DATA/f'{name}.wav'
        if p.exists(): cases.append((f'caveat_{name}',load(p),'n/a (not VAD)'))
    out={'model':'pipecat-ai/smart-turn-v3.2-cpu.onnx (BSD-2-Clause)','load_s':load_s,'threshold':0.5,'cases':[]}
    for name,x,expect in cases:
        prob,ms=predict(x)
        rec={'case':name,'seconds_audio':round(len(x)/SR,2),'expected':expect,
             'p_complete':round(prob,6),'verdict':'complete' if prob>=0.5 else 'incomplete','infer_ms':ms}
        out['cases'].append(rec)
        log('SmartTurn-v3.2',f'[turn] {name} expect={expect} p_complete={rec["p_complete"]} verdict={rec["verdict"]} {ms}ms')
    json.dump(out,open(RESULTS/'turn_results.json','w'),indent=1,ensure_ascii=False)
    return out

# ---------- VoxLock TSE (via sherpa-onnx built-in, official ONNX int8) ----------
ZH_REF = "开放时间早上九点至下午五点"  # assumed reference for SenseVoice zh.wav; raw texts shown too
def cer(ref, hyp):
    hyp = re.sub(r'[^一-鿿]', '', hyp)
    d = np.zeros((len(ref)+1, len(hyp)+1), int)
    for i in range(len(ref)+1): d[i,0] = i
    for j in range(len(hyp)+1): d[0,j] = j
    for i in range(1, len(ref)+1):
        for j in range(1, len(hyp)+1):
            d[i,j] = min(d[i-1,j]+1, d[i,j-1]+1, d[i-1,j-1]+(ref[i-1]!=hyp[j-1]))
    return round(float(d[len(ref),len(hyp)]/len(ref)),3)

def run_voxlock():
    """VoxLock target-speaker extraction, run through sherpa-onnx's built-in
    VoxLock denoiser with the official enroll+chunk_int8 ONNX weights
    (Apache-2.0). Enrollment = voice sample wav (>=3s)."""
    import sherpa_onnx
    enroll_m, chunk_m = MODELS/'voxlock_enroll.onnx', MODELS/'voxlock_chunk_int8.onnx'
    d = sense_dir()
    if not enroll_m.exists() or not chunk_m.exists() or d is None:
        msg = '[voxlock] SKIPPED: voxlock weights or sensevoice missing, run make init'
        log('VoxLock', msg)
        out = {'status':'skipped','reason':msg}
        json.dump(out, open(RESULTS/'voxlock_results.json','w'), indent=1, ensure_ascii=False); return out
    sp = speech(); zh = load(d/'test_wavs'/'zh.wav'); en2 = load(d/'test_wavs'/'en.wav')
    DATA.mkdir(exist_ok=True)
    vs_jfk, vs_zh, vs_en2 = DATA/'vox_vs_jfk.wav', DATA/'vox_vs_zh.wav', DATA/'vox_vs_en2.wav'
    write_wav(vs_jfk, sp[8*SR:11*SR]); write_wav(vs_zh, zh[:4*SR]); write_wav(vs_en2, en2[:4*SR])
    def make_den(vs, threads=1):
        cfg = sherpa_onnx.OfflineSpeechDenoiserConfig()
        cfg.model.voxlock.enroll_model = str(enroll_m)
        cfg.model.voxlock.chunk_model = str(chunk_m)
        cfg.model.voxlock.voice_sample = str(vs)
        cfg.model.num_threads = threads
        return sherpa_onnx.OfflineSpeechDenoiser(cfg)
    def mix(target, interf, db):
        it = np.tile(interf, int(np.ceil(len(target)/len(interf))))[:len(target)]
        rms = np.sqrt(np.mean(target**2)); ir = np.sqrt(np.mean(it**2))
        return (target + it*(rms/ir)*10**(db/20)).astype(np.float32)
    # ASR engines
    from faster_whisper import WhisperModel
    fw = WhisperModel(str(MODELS/'fw-base'), device='cpu', compute_type='int8')
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(d/'model.int8.onnx'), tokens=str(d/'tokens.txt'), num_threads=4, use_itn=True)
    def asr_en(x):
        segs,_ = fw.transcribe(x, language='en', beam_size=1, vad_filter=False)
        t = ' '.join(s.text for s in segs).strip(); return t, wer(REF, t)
    def asr_zh(x):
        s = rec.create_stream(); s.accept_waveform(SR, x); rec.decode_stream(s)
        return s.result.text, cer(ZH_REF, s.result.text)
    # (case, enroll_vs, input_audio, lang, note)
    cases = [
        ('en_clean_passthrough', vs_jfk, sp, 'en', 'clean target only: distortion check'),
        ('en_overlap_zh_-6dB', vs_jfk, mix(sp, zh, -6), 'en', 'JFK target + zh interferer overlapped'),
        ('en_overlap_zh_0dB', vs_jfk, mix(sp, zh, 0), 'en', 'JFK target + zh interferer equal level'),
        ('en_overlap_en2_-6dB', vs_jfk, mix(sp, en2, -6), 'en', 'JFK target + English interferer overlapped'),
        ('en_overlap_en2_0dB', vs_jfk, mix(sp, en2, 0), 'en', 'JFK target + English interferer equal level'),
        ('zh_clean_passthrough', vs_zh, zh, 'zh', 'clean zh target only: distortion check (enroll from same recording, optimistic)'),
        ('zh_overlap_jfk_-6dB', vs_zh, mix(zh, sp, -6), 'zh', 'zh target + JFK interferer overlapped'),
        ('zh_overlap_jfk_0dB', vs_zh, mix(zh, sp, 0), 'zh', 'zh target + JFK interferer equal level'),
        ('zh_overlap_en2_-6dB', vs_zh, mix(zh, en2, -6), 'zh', 'zh target + English interferer overlapped'),
        ('background_only_zh_jfk_enroll', vs_jfk, np.tile(zh,2)[:11*SR].copy(), 'en', 'no target: leakage check, output should be near-silent'),
        ('background_only_en2_jfk_enroll', vs_jfk, np.tile(en2,2)[:11*SR].copy(), 'en', 'no target, English bg: leakage check'),
        ('background_only_zh_en2_enroll', vs_en2, np.tile(zh,2)[:11*SR].copy(), 'en', 'no target, zh bg, en2 enrollment: pair-specificity check'),
    ]
    out = {'model':'VoxLock enroll+chunk_int8 ONNX via sherpa-onnx OfflineSpeechDenoiser (Apache-2.0)',
           'weights_bytes':{'enroll':enroll_m.stat().st_size,'chunk_int8':chunk_m.stat().st_size},
           'enrollment':'JFK speech[8:11] 3.0s / zh[0:4] 4.0s (zh enroll from same recording as target: optimistic)',
           'zh_reference_assumed':ZH_REF,'cases':[]}
    dens = {}
    for name, vs, x, lang, note in cases:
        if vs not in dens:
            t0=time.time(); dens[vs]=make_den(vs); out.setdefault('load_s',{})[vs.name]=round(time.time()-t0,2)
        den = dens[vs]
        t0=time.time(); y=np.array(den.run(x,SR).samples,dtype=np.float32); dt=time.time()-t0
        asr = asr_en if lang=='en' else asr_zh
        raw_text, raw_err = asr(x); ext_text, ext_err = asr(y)
        recd = {'case':name,'note':note,'audio_s':round(len(x)/SR,2),
                'voxlock_rtf_1thread':round(dt/(len(x)/SR),3),'voxlock_s':round(dt,2),
                'rms_in':round(float(np.sqrt(np.mean(x**2))),4),'rms_out':round(float(np.sqrt(np.mean(y**2))),4),
                'err_before':raw_err,'text_before':raw_text,'err_after':ext_err,'text_after':ext_text,
                'err_metric':'WER' if lang=='en' else 'CER'}
        out['cases'].append(recd)
        log('VoxLock', f'[voxlock] {name} RTF={recd["voxlock_rtf_1thread"]} {recd["err_metric"]} {raw_err}->{ext_err} before={raw_text!r} after={ext_text!r}')
    # 4-thread RTF on one case
    den4 = make_den(vs_jfk, threads=4); x = mix(sp, zh, -6)
    t0=time.time(); den4.run(x,SR); out['rtf_4threads_en_overlap_zh_-6dB']=round((time.time()-t0)/(len(x)/SR),3)
    log('VoxLock', f'[voxlock] rtf_4threads={out["rtf_4threads_en_overlap_zh_-6dB"]}')
    # timeline babble -6dB (non-overlap bg in gaps): Silero gap_fp after VoxLock vs alone / CAM++ gate
    xt, gt = build_timeline(None, babble=True, interf=zh, level_db=-6, overlap=False)
    probs,hop = silero_probs(xt); m0 = metrics(probs,hop,gt)
    yt = np.array(dens[vs_jfk].run(xt,SR).samples,dtype=np.float32)
    probs2,hop2 = silero_probs(yt); m1 = metrics(probs2,hop2,gt)
    out['timeline_babble_zh_-6dB'] = {'silero_only':{k:m0[k] for k in ('F1','rec','gap_fp_rate','detected_segments')},
        'voxlock_then_silero':{k:m1[k] for k in ('F1','rec','gap_fp_rate','detected_segments')},
        'campp_gate_reference':'see pvad_results B_diff_zh_-6dB: gap_fp 0.0 / rec 0.544 (win1.5s thr0.3)'}
    log('VoxLock', f'[voxlock] timeline_babble_zh_-6dB silero_only gap_fp={m0["gap_fp_rate"]} rec={m0["rec"]} -> voxlock+silero gap_fp={m1["gap_fp_rate"]} rec={m1["rec"]} F1={m1["F1"]} segments={m1["detected_segments"]}')
    json.dump(out, open(RESULTS/'voxlock_results.json','w'), indent=1, ensure_ascii=False)
    return out

# ---------- report ----------
def load_json(name):
    p=RESULTS/name
    return json.loads(p.read_text()) if p.exists() else None

def make_report():
    vad,asr,sense,pvad,jev,turn,vox=(load_json(n) for n in
        ('vad_results.json','asr_results.json','sense_results.json','pvad_results.json','jev_results.json','turn_results.json','voxlock_results.json'))
    L=[f'# Audio 模型实测报告','',
       f'生成时间：{datetime.datetime.now().isoformat(timespec="seconds")}；机器：{platform.platform()}；'
       f'Python {platform.python_version()}；CPU 核数 {os.cpu_count()}。',
       '本报告由 `scripts/bench.py` 从同目录 `*_results.json` 自动生成，数字为本次运行实测；'
       '逐样本原始输出见 `logs/*.log`。样本小（英文 JFK 11s + 中文 1 句），只作相对比较。','']
    if vad:
        L+=['## VAD / 判停（真值语音段 [1.0,5.0]s、[6.5,10.5]s）','',
            '| 条件 | 模型 | F1 | 静音误触发率 | 起始误差(s) | 结束误差(s) | RTF | 检测到的语音段 |',
            '|---|---|---|---|---|---|---|---|']
        for cond,ms in vad.items():
            for m,v in ms.items():
                if 'error' in v: L.append(f'| {cond} | {m} | ERROR | {v["error"]} | | | | |'); continue
                L.append(f'| {cond} | {m} | {v["F1"]} | {v["gap_fp_rate"]} | {v["onset_err_s"]} | {v["offset_err_s"]} | {v["rtf"]} | {v["detected_segments"]} |')
        L.append('')
    if asr:
        L+=['## 抗干扰 ASR','',f'参考文本：`{asr["reference_text"]}`','',
            f'波形 SNR（对齐+最优增益，dB）：{asr.get("waveform_snr_db")}','']
        for size in ('tiny','base'):
            if size not in asr: continue
            L+=[f'### faster-whisper {size}（load {asr[size].get("load_s")}s）','',
                '| 条件 | WER | RTF | 实际转写 |','|---|---|---|---|']
            for k,v in asr[size].items():
                if isinstance(v,dict): L.append(f'| {k} | {v["wer"]} | {v["rtf"]} | {v["text"]} |')
            L.append('')
    if sense:
        L+=['## SenseVoice-Small int8','',f'英文参考：`{sense.get("reference_text_en")}`','',
            '| 条件 | WER | RTF | 实际转写 |','|---|---|---|---|']
        for k,v in sense.items():
            if isinstance(v,dict): L.append(f'| {k} | {v.get("wer","-")} | {v["rtf"]} | {v["text"]} |')
        L.append('')
    if pvad:
        L+=['## Silero + CAM++ 说话人门控','',
            f'注册音：{pvad["enrollment"]}；健全性余弦：{pvad["sanity_cosine_vs_enrollment"]}','',
            '| 条件 | Silero 单独误触发/召回 | +门控(窗1.5s,阈0.3)误触发/召回/F1 | 目标余弦均值 | 背景余弦均值 |',
            '|---|---|---|---|---|']
        for c,e in pvad['conditions'].items():
            w=e['windows']['1.5']; th=w['thresholds']['0.3']; s=e['silero_only']
            L.append(f'| {c} | {s["gap_fp_rate"]} / {s["rec"]} | {th["gap_fp_rate"]} / {th["rec"]} / {th["F1"]} | {w["cos_target_mean"]} | {w["cos_gap_mean"]} |')
        L.append('')
    if jev:
        L+=['## Qwen-Audio-Jev-Tiny','']
        if jev.get('status')=='skipped': L+=[jev['reason'],'']
        else:
            L+=['| case | 音频 | 耗时(s) | 原始结果 |','|---|---|---|---|']
            for c in jev.get('cases',[]):
                L.append(f'| {c["case"]} | {c["audio"]} | {c["seconds"]} | `{json.dumps(c["result"],ensure_ascii=False)[:200]}` |')
            L.append('')
    if turn:
        L+=['## Smart Turn v3.2 语义判停（P(complete)，阈值 0.5）','']
        if turn.get('status')=='skipped': L+=[turn['reason'],'']
        else:
            L+=[f'模型：{turn["model"]}；加载 {turn["load_s"]}s。注意：它不是 VAD，纯静音/噪声也会给高分（caveat 行），须在 VAD 检出语音轮次后的静音点调用。','',
                '| case | 音频(s) | 期望 | P(complete) | 判定 | 推理(ms) |','|---|---|---|---|---|---|']
            for c in turn['cases']:
                L.append(f'| {c["case"]} | {c["seconds_audio"]} | {c["expected"]} | {c["p_complete"]} | {c["verdict"]} | {c["infer_ms"]} |')
            L.append('')

    if vox:
        L+=['## VoxLock 目标说话人提取（sherpa-onnx 内置 + 官方 ONNX int8）','']
        if vox.get('status')=='skipped': L+=[vox['reason'],'']
        else:
            L+=[f'模型：{vox["model"]}；权重字节 {vox["weights_bytes"]}；注册音：{vox["enrollment"]}。',
                f'中文参考（假设）：`{vox["zh_reference_assumed"]}`，CER 按此算，原始转写一并列出。',
                f'4 线程 RTF（en_overlap_zh_-6dB）：{vox.get("rtf_4threads_en_overlap_zh_-6dB")}','',
                '| case | 指标 | 提取前 | 提取后 | RTF(1线程) | RMS in→out |','|---|---|---|---|---|---|']
            for c in vox['cases']:
                L.append(f'| {c["case"]} | {c["err_metric"]} | {c["err_before"]} | {c["err_after"]} | {c["voxlock_rtf_1thread"]} | {c["rms_in"]}→{c["rms_out"]} |')
            L+=['','提取前后实际转写：','']
            for c in vox['cases']:
                L+=[f'- **{c["case"]}**（{c["note"]}）',f'  - 前：{c["text_before"]}',f'  - 后：{c["text_after"]}']
            tb=vox.get('timeline_babble_zh_-6dB')
            if tb:
                L+=['',f'时间轴背景人声 -6dB（间隙非重叠）：Silero 单独 gap_fp={tb["silero_only"]["gap_fp_rate"]} rec={tb["silero_only"]["rec"]}；'
                    f'VoxLock→Silero gap_fp={tb["voxlock_then_silero"]["gap_fp_rate"]} rec={tb["voxlock_then_silero"]["rec"]} F1={tb["voxlock_then_silero"]["F1"]} '
                    f'段={tb["voxlock_then_silero"]["detected_segments"]}；CAM++ 门控参照：{tb["campp_gate_reference"]}','']
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/'report.md').write_text('\n'.join(L))
    print(f'[report] wrote {RESULTS/"report.md"}')

def main():
    cmd=sys.argv[1] if len(sys.argv)>1 else 'all'
    LOGS.mkdir(parents=True,exist_ok=True)
    if cmd in ('all','vad'): run_vad()
    if cmd in ('all','asr'): run_asr()
    if cmd in ('all','sense'): run_sense()
    if cmd in ('all','pvad'): run_pvad()
    if cmd in ('all','jev'): run_jev()
    if cmd in ('all','turn'): run_turn()
    if cmd in ('all','voxlock'): run_voxlock()
    if cmd in ('all','report'): make_report()

if __name__=='__main__':
    main()
