"""Получение сабмита из локального checkpoint без повторного обучения.

Функции подготовки и декодирования совпадают с улучшенным ноутбуком.
"""
import argparse,os,json,math,re,sys
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf-8')
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
MODEL_NAME='deepvk/RuModernBERT-base'
MODEL_REVISION='8aee6f818db9070b635a549580dc64dcfa03e39a'
MAX_LENGTH,STRIDE=512,128
BATCH_SIZE=16
DEVICE=torch.device('cuda')
DTYPE=torch.bfloat16
os.environ['HF_HOME']=str(ROOT/'.cache'/'huggingface')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['USE_HUB_KERNELS']='0'
os.environ['TOKENIZERS_PARALLELISM']='false'
from transformers import AutoConfig,AutoModelForQuestionAnswering,AutoTokenizer
# Эти веса используются collate только при обучении и не входят во входы encoder.
train_features=[None]*4
vertical_counts={v:1 for v in ['Goods','Transport','Realty','Services']}

def load_split(name):
    frame = pd.read_csv(ROOT / 'data' / f'{name}.csv', dtype=str, keep_default_na=False)
    frame['messages'] = frame.payload.map(json.loads)
    for messages in frame.messages:
        assert isinstance(messages, list)
        assert all(type(m['side']) is bool and isinstance(m['text'], str) for m in messages)
    frame['chars'] = frame.messages.map(lambda ms: sum(len(m['text']) for m in ms))
    frame['n_messages'] = frame.messages.map(len)
    return frame

def make_context(row):
    context = f'Категория: {row.vertical}\n'
    buyer_ranges = []
    previous=None
    for mi, message in enumerate(row.messages):
        text=message['text']
        if re.fullmatch(r'\s*(?:<(?:IMAGE|VIDEO)>|<PHONE-#[0-9]+>|<LOGIN-#[0-9]+>)\s*',text):
            continue
        signature=(message['side'],text)
        if signature==previous:
            continue
        previous=signature
        context += ('Продавец: ' if message['side'] else 'Покупатель: ')
        start = len(context)
        context += message['text']
        if not message['side']:
            buyer_ranges.append((start, len(context), mi))
        context += '\n'
    return context, buyer_ranges

def gold_spans(context, buyer_ranges, target):
    if target == 'NONE': return []
    spans = []
    for a,b,_ in buyer_ranges:
        pos = context.find(target, a, b)
        while pos >= 0:
            end = pos+len(target)
            penalty = int(pos>a and context[pos-1].isdigit()) + int(end<b and context[end].isdigit())
            spans.append((penalty, pos, end))
            pos = context.find(target, pos+1, b)
    spans.sort()
    return [(s,e) for _,s,e in spans]

def build_features(frame, training=False):
    features, contexts = [], []
    omitted = 0
    for ri,row in enumerate(frame.itertuples()):
        context, buyer_ranges = make_context(row)
        contexts.append(context)
        spans = gold_spans(context, buyer_ranges, row.target) if training else []
        encoding = tokenizer(context, max_length=MAX_LENGTH, stride=STRIDE, truncation=True,
                             return_overflowing_tokens=True, return_offsets_mapping=True)
        row_features = []
        for wi, ids in enumerate(encoding['input_ids']):
            offsets = encoding['offset_mapping'][wi]
            trimmed=[]
            for a,b in offsets:
                while a<b and context[a].isspace(): a+=1
                while b>a and context[b-1].isspace(): b-=1
                trimmed.append((a,b))
            offsets=trimmed
            owner = [-1]*len(ids)
            for ti,(s,e) in enumerate(offsets):
                if s==e: continue
                for a,b,mi in buyer_ranges:
                    if a<=s and e<=b:
                        owner[ti] = mi
                        break
            start,end = 0,0
            pairs=[]
            if training and spans:
                for gs,ge in spans:
                    si = next((i for i,(s,e) in enumerate(offsets) if s<=gs<e and owner[i]>=0), None)
                    ei = next((i for i,(s,e) in enumerate(offsets) if s<ge<=e and owner[i]>=0), None)
                    if si is not None and ei is not None:
                        pairs.append((si,ei))
                        if start==0: start,end=si,ei
            row_features.append(dict(input_ids=ids, attention_mask=encoding['attention_mask'][wi],
                token_type_ids=encoding.get('token_type_ids', [[0]*len(x) for x in encoding['input_ids']])[wi],
                offsets=offsets, owner=owner, row=ri, start=start, end=end, gold_pairs=pairs or [(0,0)], vertical=row.vertical))
        if training:
            # Не позволяем очень длинным чатам создавать десятки отрицательных окон.
            positives = [f for f in row_features if f['start'] != 0]
            negatives = [f for f in row_features if f['start'] == 0]
            if spans and not positives:
                omitted += 1
                continue
            row_features = positives + negatives[:2]
        features.extend(row_features)
    print('Окон:',len(features),'; диалогов:',len(frame),'; исключено при выравнивании:',omitted)
    return features,contexts

def collate(features):
    length = math.ceil(max(len(f['input_ids']) for f in features)/8)*8
    batch = {}
    for key in ['input_ids', 'attention_mask', 'token_type_ids']:
        pad = tokenizer.pad_token_id if key=='input_ids' else 0
        batch[key] = torch.tensor([f[key]+[pad]*(length-len(f[key])) for f in features], dtype=torch.long)
    batch['allowed'] = torch.tensor([[True]+[x>=0 for x in f['owner'][1:]]+[False]*(length-len(f['input_ids'])) for f in features])
    batch['start'] = torch.tensor([f['start'] for f in features])
    batch['end'] = torch.tensor([f['end'] for f in features])
    n_pairs=max(len(f.get('gold_pairs',[(0,0)])) for f in features)
    batch['pairs']=torch.tensor([f.get('gold_pairs',[(0,0)])+[(0,0)]*(n_pairs-len(f.get('gold_pairs',[(0,0)]))) for f in features])
    batch['pair_mask']=torch.tensor([[True]*len(f.get('gold_pairs',[(0,0)]))+[False]*(n_pairs-len(f.get('gold_pairs',[(0,0)]))) for f in features])
    batch['weight'] = torch.tensor([len(train_features)/(4*vertical_counts[f['vertical']]) for f in features])
    return batch

@torch.inference_mode()
def predict_raw(features, contexts):
    model.eval()
    answers = ['NONE']*len(contexts)
    margins = np.full(len(contexts), -1e9, dtype=np.float64)
    order = sorted(range(len(features)),key=lambda i:len(features[i]['input_ids']))
    for offset in range(0,len(order),12):
        fs = [features[i] for i in order[offset:offset+12]]
        batch = collate(fs)
        inputs = {k:batch[k].to(DEVICE) for k in ['input_ids','attention_mask']}
        with torch.autocast('cuda', dtype=DTYPE):
            output = model(**inputs)
        starts = output.start_logits.float().cpu().numpy()
        ends = output.end_logits.float().cpu().numpy()
        for f,sl,el in zip(fs,starts,ends):
            owner = np.asarray(f['owner'])
            sl,el = sl[:len(owner)].copy(),el[:len(owner)].copy()
            null_score = float(sl[0]+el[0])
            sl[owner<0] = -1e9
            el[owner<0] = -1e9
            # Все возможные начала и длины до 32 токенов, без эвристики top-k.
            best_score,best_span = -1e9,None
            for length in range(1,min(32,len(owner))+1):
                n = len(owner)-length+1
                score = sl[:n]+el[length-1:]
                valid = (owner[:n]>=0)&(owner[:n]==owner[length-1:])
                score[~valid] = -1e9
                si = int(np.argmax(score))
                if score[si]>best_score:
                    best_score=float(score[si]); best_span=(si,si+length-1)
            if best_span is not None and best_score-null_score>margins[f['row']]:
                si,ei=best_span
                a,b=f['offsets'][si][0],f['offsets'][ei][1]
                span=contexts[f['row']][a:b].strip()
                if span:
                    margins[f['row']] = best_score-null_score
                    answers[f['row']] = span
    return np.asarray(answers),margins

def main():
    global model,tokenizer,ROOT,DTYPE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'artifacts_v2'/'best_model.pt')
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--output',type=Path,default=ROOT/'answer.csv')
    parser.add_argument('--threshold',type=float,default=-2.5)
    args=parser.parse_args()
    if not torch.cuda.is_available():parser.error('Для проверенной конфигурации нужна CUDA GPU.')
    if not args.checkpoint.is_file():parser.error('Нет checkpoint. Сначала выполните reproduce.py или ноутбук.')
    torch.set_num_threads(min(6,os.cpu_count() or 1))
    torch.backends.cuda.matmul.allow_tf32=True
    DTYPE=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME,revision=MODEL_REVISION,use_fast=True)
    config=AutoConfig.from_pretrained(MODEL_NAME,revision=MODEL_REVISION)
    config._attn_implementation='sdpa'
    model=AutoModelForQuestionAnswering.from_config(config).to(DEVICE)
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True))
    frame=pd.read_csv(args.data_dir/'test.csv',dtype=str,keep_default_na=False)
    frame['messages']=frame.payload.map(json.loads)
    assert frame.chat_id.is_unique
    features,contexts=build_features(frame)
    answers,margins=predict_raw(features,contexts)
    predictions=np.where(margins>args.threshold,answers,'NONE')
    result=pd.DataFrame({'chat_id':frame.chat_id,'target_price':predictions})
    result.to_csv(args.output,index=False,encoding='utf-8')
    check=pd.read_csv(args.output,dtype=str,keep_default_na=False)
    assert list(check.columns)==['chat_id','target_price']
    assert check.chat_id.tolist()==frame.chat_id.tolist()
    assert check.target_price.ne('').all() and len(check)==len(frame)
    for row,pred in zip(frame.itertuples(),predictions):
        assert pred=='NONE' or any(pred in m['text'] for m in row.messages if not m['side'])
    print(f'Готово: {args.output}, {len(check)} строк, threshold={args.threshold}')

if __name__=='__main__':main()
