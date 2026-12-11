#!/usr/bin/env python3
"""pj-5 評価統合の単一ファイル版。Python 3.10+。
コマンド: extract, pack, validate, align, fix-labels, self-test。
学習・FT・既存の比較指標の本体は既存リポジトリを利用する。
"""
import sys
# --- extract_demo_npz.py ---
"""生動画から MoSu 論文準拠の近似特徴量を作成。見どころ推定モデルの学習・推論は行わない。"""
import argparse
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
import numpy as np

MODELS = {'visual': 'openai/clip-vit-large-patch14',
          'audio': 'MIT/ast-finetuned-audioset-10-10-0.4593',
          'text': 'FacebookAI/roberta-base'}
SR = 16000

def probe(path):
    data = json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)]))
    v = next(s for s in data['streams'] if s['codec_type']=='video')
    for value in (v.get('duration'), data['format'].get('duration')):
        try:
            d=float(value)
            if math.isfinite(d) and d>0: break
        except (TypeError, ValueError): pass
    else: raise ValueError('動画長を取得できません')
    return d, any(s['codec_type']=='audio' for s in data['streams'])

def validate(arrays):
    n = len(arrays['visual'])
    if n<1: raise ValueError('空の特徴量')
    for k in MODELS:
        a=arrays[k]
        if a.shape!=(n,768) or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError(f'{k}: 不正な特徴量 {a.shape} {a.dtype}')
    return n

def save_npz(out, arrays):
    validate(arrays)
    out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent,suffix='.npz',delete=False) as f: tmp=Path(f.name)
    try:
        np.savez_compressed(tmp, **arrays); tmp.replace(out)
    finally: tmp.unlink(missing_ok=True)

def chunks(n,b):
    for i in range(0,n,b): yield range(i,min(i+b,n))

def visual_features(path,n,batch,device):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPImageProcessor
    model=CLIPModel.from_pretrained(MODELS['visual']).to(device).eval()
    proc=CLIPImageProcessor.from_pretrained(MODELS['visual'])
    out=[]
    with tempfile.TemporaryDirectory() as folder:
        # 0秒基準、1fps。端数の最後のフレームが不足する場合のみ末尾を再利用。
        subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(path),'-map','0:v:0','-vf','fps=1:start_time=0:round=up:eof_action=pass','-frames:v',str(n),str(Path(folder)/'%08d.png')],check=True)
        frames=sorted(Path(folder).glob('*.png'))
        if not frames:
            p=Path(folder)/'first.png'
            subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(path),'-frames:v','1',str(p)],check=True); frames=[p]
        if len(frames)<n-1: raise ValueError(f'映像フレーム不足 {len(frames)}/{n}')
        if len(frames)<n: print('警告: 最終端数秒に直前の映像を使用'); frames += [frames[-1]]*(n-len(frames))
        with torch.inference_mode():
            for ix in chunks(n,batch):
                images=[]
                for i in ix:
                    with Image.open(frames[i]) as im: images.append(im.convert('RGB'))
                pixels=proc(images=images,return_tensors='pt').pixel_values.to(device)
                x=model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
                out.append(x.float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)

def read_audio(path,has_audio,allow_silent,n):
    if not has_audio:
        if not allow_silent: raise ValueError('音声なし。許容するなら --allow-silent を明示')
        return np.zeros(n*SR,dtype=np.float32)
    raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),'-map','0:a:0','-af','aresample=async=1:first_pts=0','-ac','1','-ar',str(SR),'-f','f32le','pipe:1'])
    x=np.frombuffer(raw,dtype='<f4').copy()
    if not len(x): raise ValueError('音声デコード結果が空')
    return x[:n*SR]

def audio_window(x,t):
    # tを中心とする10秒、動画端の外側は無音で補う
    start=(t-5)*SR; end=(t+5)*SR
    y=np.zeros(10*SR,dtype=np.float32)
    lo=max(0,start); hi=min(len(x),end)
    if hi>lo: y[lo-start:hi-start]=x[lo:hi]
    return y

def audio_features(wave,n,batch,device):
    import torch
    from transformers import ASTFeatureExtractor, ASTModel
    proc=ASTFeatureExtractor.from_pretrained(MODELS['audio'])
    model=ASTModel.from_pretrained(MODELS['audio']).to(device).eval()
    out=[]
    with torch.inference_mode():
        for ix in chunks(n,batch):
            inputs=proc([audio_window(wave,t) for t in ix],sampling_rate=SR,return_tensors='pt')
            z=model(**{k:v.to(device) for k,v in inputs.items()}).last_hidden_state[:,0,:]
            out.append(z.float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)

def clean_text(text):
    return ' '.join(re.sub(r'\[[^\]]*\]|<[^>]*>|\{[^}]*\}', ' ',text).split())

def load_segments(path):
    if Path(path).suffix.lower()=='.json':
        data=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        data=data['segments'] if isinstance(data,dict) else data
        return [(float(s['start']),float(s['end']),str(s['text'])) for s in data]
    import pysubs2
    subs=pysubs2.load(str(path),encoding='utf-8-sig')
    return [(s.start/1000,s.end/1000,s.plaintext) for s in subs]

def transcribe(wave,device,model_size):
    import whisper
    # MoSu は英語に翻訳された字幕を利用。ローカル動画では Whisper 翻訳を代用。
    model=whisper.load_model(model_size,device=device)
    result=model.transcribe(wave,task='translate',fp16=device.startswith('cuda'),verbose=None)
    return [(float(s['start']),float(s['end']),str(s['text'])) for s in result['segments']]

def subtitle_assignment(segments,n):
    """各秒の区間との重複が最大の字幕を採用。欠損は -1。"""
    idx=np.full(n,-1,dtype=int); best=np.zeros(n)
    texts=[]
    for start,end,txt in sorted(segments,key=lambda s:(s[0],s[1])):
        txt=clean_text(txt)
        if not txt or not math.isfinite(start) or not math.isfinite(end) or end<=start: continue
        j=len(texts); texts.append(txt)
        for t in range(max(0,math.floor(start)),min(n,math.ceil(end))):
            overlap=max(0,min(t+1,end)-max(t,start))
            if overlap>best[t]: best[t]=overlap; idx[t]=j
    return texts,idx

def text_features(segments,n,batch,device):
    import torch
    from transformers import AutoTokenizer,AutoModel
    tok=AutoTokenizer.from_pretrained(MODELS['text'])
    model=AutoModel.from_pretrained(MODELS['text']).to(device).eval()
    texts,idx=subtitle_assignment(segments,n)
    with torch.inference_mode():
        # 論文の <pad> 1トークンを直接入力した既定ベクトル（マスクは有効）。
        ids=torch.tensor([[tok.pad_token_id]],device=device)
        default=model(input_ids=ids,attention_mask=torch.ones_like(ids)).last_hidden_state[0,0].float().cpu().numpy()
        out=np.repeat(default[None,:],n,axis=0)
        vectors=[]
        for ix in chunks(len(texts),batch):
            inputs=tok([texts[i] for i in ix],padding=True,truncation=True,max_length=512,return_tensors='pt')
            z=model(**{k:v.to(device) for k,v in inputs.items()}).last_hidden_state[:,0,:]
            vectors.append(z.float().cpu().numpy())
        if vectors:
            v=np.concatenate(vectors); mask=idx>=0; out[mask]=v[idx[mask]]
    return out.astype(np.float32)

def main_extract():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--subtitles',type=Path,help='英語の SRT/VTT/JSON。省略時は Whisper 翻訳')
    p.add_argument('--whisper-model',default='small'); p.add_argument('--device',default='auto')
    p.add_argument('--batch',type=int,default=4); p.add_argument('--allow-silent',action='store_true')
    p.add_argument('--rounding',choices=['ceil','floor'],default='ceil')
    a=p.parse_args()
    import torch
    if a.batch<1: p.error('--batch は1以上')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    duration,has_audio=probe(a.video); n=math.ceil(duration) if a.rounding=='ceil' else math.floor(duration)
    if n<1: raise ValueError('動画が短すぎます')
    wave=read_audio(a.video,has_audio,a.allow_silent,n)
    print(f'duration={duration:.6f}, T={n}, device={device}',flush=True)
    def clear():
        if device.startswith('cuda'): torch.cuda.empty_cache()
    print('visual...',flush=True); visual=visual_features(a.video,n,a.batch,device); clear()
    print('audio...',flush=True); audio=audio_features(wave,n,a.batch,device); clear()
    print('text...',flush=True)
    segments=load_segments(a.subtitles) if a.subtitles else (transcribe(wave,device,a.whisper_model) if has_audio else [])
    clear(); text=text_features(segments,n,a.batch,device); clear()
    save_npz(a.out,dict(visual=visual,audio=audio,text=text))
    meta={'video_id':a.out.stem,'duration_sec':duration,'num_scores':n,'rounding':a.rounding,'models':MODELS,'subtitle_source':str(a.subtitles) if a.subtitles else 'whisper_translate','has_audio':has_audio,'reproduction':'paper-based approximation'}
    a.out.with_suffix('.meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(a.out, {k:(n,768) for k in MODELS})


# --- pack_mosu_npz.py ---
"""既存の MoSu 配布済み特徴量を変更せず NPZ にまとめる。"""
import argparse
from pathlib import Path
from contextlib import ExitStack
import numpy as np

def main_pack():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--video-id',required=True)
    src=p.add_mutually_exclusive_group(required=True); src.add_argument('--data-dir',type=Path); src.add_argument('--mosu-dir',type=Path)
    p.add_argument('--out',type=Path,required=True); a=p.parse_args(); vid=a.video_id
    if a.data_dir:
        arrays={k:np.load(a.data_dir/'features'/k/f'{vid}.npy',allow_pickle=False).astype(np.float32) for k in MODELS}
    else:
        import h5py
        names={'visual':'clip','audio':'ast','text':'roberta'}
        with ExitStack() as st:
            arrays={k:np.asarray(st.enter_context(h5py.File(a.mosu_dir/f'mosu_feat_{k}_{suffix}.h5','r'))[vid],dtype=np.float32) for k,suffix in names.items()}
    save_npz(a.out,arrays); print(a.out,{k:v.shape for k,v in arrays.items()})


# --- validate_npz.py ---
import argparse
from pathlib import Path
import numpy as np

def main_validate():
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+',type=Path);a=p.parse_args()
    for path in a.files:
        with np.load(path,allow_pickle=False) as f:
            if set(f.files)!=set(MODELS): raise ValueError(f'{path}: キー不一致 {f.files}')
            arr={k:f[k] for k in MODELS};n=validate(arr)
            print(path,'OK',n,{k:(v.shape,str(v.dtype),float(v.mean()),float(v.std())) for k,v in arr.items()})



# --- align_eval_inputs.py ---
"""正解・各モデル予測の末尾1秒だけの違いを監査し、同一時間軸で評価できるCSVを作る。"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def read(path):
    df=pd.read_csv(path,dtype={'video_id':str},keep_default_na=False)
    df=df[['video_id','t','score']].copy()
    for k in ('t','score'): df[k]=pd.to_numeric(df[k],errors='raise')
    if df.empty or (df.video_id.str.strip()=='').any() or not np.isfinite(df[['t','score']]).all().all(): raise ValueError(f'{path}: 不正な値')
    if ((df.score<0)|(df.score>1)).any(): raise ValueError(f'{path}: score範囲外')
    groups={}
    for vid,g in df.groupby('video_id',sort=True):
        g=g.sort_values('t'); ts=g.t.to_numpy()
        if not np.array_equal(ts,np.arange(len(g))): raise ValueError(f'{path}: {vid} 時刻欠損・重複')
        groups[vid]=g
    return groups

def align(groups):
    ids=set(groups[0]); out=[[] for _ in groups]; audit=[]
    if any(set(g)!=ids for g in groups): raise ValueError('動画ID集合が不一致。自動除外しません')
    for vid in sorted(ids):
        sizes=[len(g[vid]) for g in groups]; n=min(sizes)
        if max(sizes)-n>1: raise ValueError(f'{vid}: 2秒以上の差 {sizes}')
        if max(sizes)!=n: audit.append({'video_id':vid,'used_seconds':n,**{f'input_{i}_seconds':s for i,s in enumerate(sizes)}})
        for i,g in enumerate(groups): out[i].append(g[vid].iloc[:n])
    return [pd.concat(x,ignore_index=True) for x in out],audit

def main_align():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--truth',type=Path,required=True);p.add_argument('--preds',nargs='+',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
    paths=[a.truth,*a.preds]; names=['truth',*[p.stem for p in a.preds]]
    if len(set(names))!=len(names): raise ValueError('出力名が重複')
    frames,audit=align([read(p) for p in paths]); a.out_dir.mkdir(parents=True,exist_ok=True)
    pred_dir=a.out_dir/'preds';pred_dir.mkdir(exist_ok=True)
    for i,(name,df) in enumerate(zip(names,frames)): df.to_csv((a.out_dir if i==0 else pred_dir)/f'{name}.csv',index=False)
    pd.DataFrame(audit,columns=['video_id','used_seconds',*[f'input_{i}_seconds' for i in range(len(paths))]]).to_csv(a.out_dir/'alignment_audit.csv',index=False)
    print('末尾調整動画数:',len(audit),'入力順:',[str(p) for p in paths])


# --- fix_labels.py ---
"""既存 highlight_eval.py の1秒不足許容だけを安全に適用する。"""
import argparse
from pathlib import Path

def main_fix_labels():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--file',type=Path,default=Path('evaluation/highlight_eval.py')); a=p.parse_args()
    s=a.file.read_text(encoding='utf-8'); old='if len(scores) not in (n, n + 1):'; new='if len(scores) not in (n - 1, n, n + 1):'
    if new in s: print('すでに修正済み'); return
    if s.count(old)!=1: raise SystemExit('既存コードが想定と違います。手動確認してください。')
    s=s.replace(old,new).replace('metadata の duration（整数）より1秒長いことがある','metadata の duration（整数）と1秒ずれることがある')
    a.file.write_text(s,encoding='utf-8'); print('修正:',a.file)

def self_test():
    import pandas as pd
    x=np.ones(2*SR,dtype=np.float32)
    assert audio_window(x,0).sum()==2*SR
    texts,idx=subtitle_assignment([(0.2,1.5,'[Music] Hello'),(1.5,2.2,'Bye')],4)
    assert texts==['Hello','Bye'] and idx.tolist()==[0,0,1,-1]
    with tempfile.TemporaryDirectory() as folder:
        d=Path(folder)
        save_npz(d/'test.npz',{k:np.zeros((2,768),np.float32) for k in MODELS})
        with np.load(d/'test.npz',allow_pickle=False) as f:
            assert validate({k:f[k] for k in f.files})==2
        for name,n in [('truth',2),('pred',3)]:
            pd.DataFrame({'video_id':['001']*n,'t':range(n),'score':np.linspace(0,1,n)}).to_csv(d/f'{name}.csv',index=False)
        result,audit=align([read(d/'truth.csv'),read(d/'pred.csv')])
        assert len(audit)==1 and all(len(f)==2 for f in result)
        try: align([read(d/'truth.csv'),{'001':pd.concat([result[1]]*3)}])
        except ValueError: pass
        else: raise AssertionError('2秒以上の差を拒否できない')
    print('PASS: NPZ, 音声窓, 字幕割当, 評価時間軸')

if __name__=='__main__':
    commands={'extract':main_extract,'pack':main_pack,'validate':main_validate,'align':main_align,'fix-labels':main_fix_labels,'self-test':self_test}
    if len(sys.argv)<2 or sys.argv[1] in ('-h','--help'):
        print(__doc__)
        print('各コマンドの詳細: python pj5_evaluation.py COMMAND --help')
    elif sys.argv[1] not in commands:
        sys.exit('不明なコマンド: '+sys.argv[1])
    else:
        cmd=sys.argv.pop(1)
        commands[cmd]()
