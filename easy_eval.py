"""Easy Turn author model architecture, CPU replay on fixed audio prefixes."""
import argparse,os,re,time,json,csv,subprocess, sys,hashlib
from pathlib import Path
import torch, numpy as np, yaml, librosa
from transformers import AutoModelForCausalLM, AutoConfig, GenerationConfig
from bench import SR,read,ort_session,smart
from public_noise import decode, add_colored_noise
root=Path('models/Easy-Turn-main/Easy_Turn').resolve()
sys.path.insert(0,str(root))
from wenet.transformer.encoder import TransformerEncoder
from wenet.llm_asr.llmasr_model import LLMASR_Model
torch.set_num_threads(4)
ecfg=yaml.safe_load((root/'examples/wenetspeech/whisper/conf/train.yaml').read_text())
prompt=yaml.safe_load((root/'examples/wenetspeech/whisper/conf/prompt.yaml').read_text())['<TRANSCRIBE> <BACKCHANNEL> <COMPLETE>'][1]
qwen=Path('models/qwen').resolve()
# The published checkpoint includes every learned weight, including the Qwen backbone.
# Build from the official architecture config and reject unresolved parameter keys.
from unittest.mock import patch
def from_config(*args,**kwargs):
    lm=AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(qwen,local_files_only=True))
    lm.generation_config=GenerationConfig.from_pretrained(qwen,local_files_only=True)
    return lm
encoder=TransformerEncoder(ecfg['input_dim'],global_cmvn=None,**ecfg['encoder_conf'])
with patch.object(AutoModelForCausalLM,'from_pretrained',side_effect=from_config):
    model=LLMASR_Model(encoder=encoder,encoder_output_dim=ecfg['encoder_conf']['output_size'],
       llm_path=str(qwen),lora=False,is_inference=True,downsample_rate=ecfg['downsample_rate'],
       adapter_type=ecfg['adapter_type'],speech_token_num=ecfg['speech_token_num'],train_speech_out=True)
sd=torch.load(os.environ.get('EASY_CKPT','models/easy.pt'),map_location='cpu',weights_only=True,mmap=True)
if 'model' in sd and isinstance(sd['model'],dict):sd=sd['model']
if 'state_dict' in sd and isinstance(sd['state_dict'],dict):sd=sd['state_dict']
r=model.load_state_dict(sd,strict=False,assign=True)
print('load:',r,flush=True)
param_keys=set(dict(model.named_parameters(remove_duplicate=False)))
assert not (set(r.missing_keys)&param_keys),r
model=model.float().eval()
model.max_length=65
sm=ort_session('models/smart.onnx')
filters=torch.from_numpy(librosa.filters.mel(sr=16000,n_fft=400,n_mels=80))
win=torch.hann_window(400)
@torch.inference_mode()
def predict(x):
    st=torch.stft(torch.from_numpy(x),400,160,window=win,return_complex=True)
    mel=filters @ st[..., :-1].abs().square()
    feature=mel.clamp(min=1e-10).log10()
    feature=((feature.maximum(feature.max()-8)+4)/4).T.unsqueeze(0)
    stime=time.perf_counter()
    output=model.generate(wavs=feature,wavs_len=torch.tensor([feature.shape[1]]),prompt=prompt)[0]
    ms=(time.perf_counter()-stime)*1000
    lab=re.findall(r'<(incomplete|complete|backchannel|wait)>',output.lower())
    return (lab[-1] if lab else 'unknown',output,ms)
def each(public_all=False, public_noise=False, remaining=False):
    if public_all:
        from input_manifest import verify
        manifest, count = ('public/remaining/manifest.json', 204) if remaining else ('public_manifest.json', 96)
        for m in verify(manifest,count):
            x=decode(m['file'])
            if remaining:
                yield m['id'],'clean',m['expected'],x,None
                noisy,noise_sha256=add_colored_noise(x,m['id'])
                yield m['id'],'pink_5dB',m['expected'],noisy,noise_sha256
                continue
            noise_sha256=None
            if public_noise: x,noise_sha256=add_colored_noise(x,m['id'])
            yield m['id'],'public_zh_96_pink_5dB' if public_noise else 'public_zh_96',m['expected'],x,noise_sha256
        return
    for p in sorted((root.parent/'samples').glob('*.wav')):
        if not p.name.startswith(('complete_','incomplete_')):continue
        x=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-ar','16000','-ac','1','-f','s16le','-']),'<i2').astype(np.float32)/32768
        yield p.stem,'author_examples',p.name.split('_')[0],x,None
    if Path('public_manifest.json').is_file():
        for label in ('complete','incomplete'):
            found=[m for m in json.loads(Path('public_manifest.json').read_text()) if m['expected']==label and 'error' not in m]
            for m in found[:12]:
                x=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',m['file'],'-ar','16000','-ac','1','-f','s16le','-']),'<i2').astype(np.float32)/32768
                yield m['id'],'public_zh_subset',label,x,None
    for m in json.loads(Path('manifest.json').read_text()):
        x=read(m['file'])
        if m['group']=='incomplete_pause' and m['id'].endswith('_800'):
            t=m['pause_end']-int(.48*SR); label='incomplete'
        elif m['group'] in ('short_end','long_end'):
            t=m['end_sample']+int(.32*SR); label='complete'
        else: continue
        yield m['id'],m['noise'],label,x[:t],None
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-all',action='store_true',help='Evaluate all 96 verified Mandarin clips only')
    parser.add_argument('--public-noise',action='store_true',help='Apply paired 5 dB colored noise to public clips')
    parser.add_argument('--remaining',type=Path,metavar='OUTPUT_CSV',help='Evaluate both conditions for the 204 additional clips')
    args=parser.parse_args()
    if args.public_noise and not args.public_all:
        parser.error('--public-noise requires --public-all')
    if args.remaining and (args.public_all or args.public_noise):
        parser.error('--remaining is independent of the original public modes')
    filename=('easy_public_noise_results.csv' if args.public_noise else 'easy_public_results.csv') if args.public_all else 'easy_prefix_results.csv'
    fields=['id','condition','expected','easy','easy_output','easy_ms','smart_probability','smart']
    if args.public_noise: fields.append('noise_sha256')
    if args.remaining:
        filename=args.remaining
        fields=['id','condition','expected','easy','easy_output','easy_ms','input_sha256']
    with open(filename,'x' if args.remaining else 'w') as fp:
        w=csv.DictWriter(fp,fieldnames=fields,lineterminator='\n');w.writeheader()
        for id,c,label,x,noise_sha256 in each(args.public_all or args.remaining,args.public_noise,args.remaining):
            easy,msg,ms=predict(x)
            row=dict(id=id,condition=c,expected=label,easy=easy,easy_output=msg,easy_ms=round(ms,2))
            if args.remaining:
                row['input_sha256']=hashlib.sha256(x.tobytes()).hexdigest()
            else:
                score=smart(sm,x)
                row.update(smart_probability=score,smart='complete' if score>.5 else 'incomplete')
            if args.public_noise: row['noise_sha256']=noise_sha256
            w.writerow(row);fp.flush();print(row,flush=True)
if __name__=='__main__':main()
