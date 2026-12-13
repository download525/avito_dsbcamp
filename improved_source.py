# %% [markdown]
# # Максимальная цена покупателя: лучшая версия RuModernBERT
#
# Первая версия получила 0.84377 на внешнем тесте. Вторая версия проверяет новый encoder,
# расширенный контекст, удаление служебных медиа-реплик, повторное предъявление положительных
# Services и marginal likelihood при нескольких вхождениях target.
# [RuModernBERT-base, patched tokenizer](https://huggingface.co/deepvk/RuModernBERT-base)
#
# Важно: прежний holdout уже просмотрен при разборе ошибок. В этом эксперименте он
# является контрольной частью разработки, а не новой независимой оценкой. Метки test
# недоступны; внешний результат первой версии не используется для подбора отдельных ответов.
# Цена возвращается срезом исходного текста, без изменения регистра и форматирования.
# Продавец нужен как контекст, но его реплики не являются допустимым источником ответа.
#
# Источники подхода:
# - [Hugging Face: extractive QA и offset mapping](https://huggingface.co/docs/transformers/en/tasks/question_answering)
# - [RuModernBERT: описание предобученной модели](https://huggingface.co/deepvk/RuModernBERT-base)
#
# Запускать ячейки сверху вниз из папки проекта. Нужна NVIDIA GPU; конфигурация рассчитана
# на RTX 4050 6 ГБ. `requirements.txt` содержит версии окружения выполненного запуска.
# Данные диалогов обрабатываются локально; из Hugging Face скачиваются только веса модели.

# %%
import os, sys, json, re, time, random, math, hashlib, platform
from pathlib import Path
from collections import Counter, defaultdict
from contextlib import nullcontext
import numpy as np
import pandas as pd
from IPython.display import display

ROOT = Path.cwd()
ART = ROOT / 'artifacts_v2'
ART.mkdir(exist_ok=True)
os.environ['HF_HOME'] = str(ROOT / '.cache' / 'huggingface')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['USE_HUB_KERNELS'] = '0'  # Используем встроенные CUDA-операции PyTorch, без загрузки внешних kernels.
SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
VERTICALS = ['Goods', 'Transport', 'Realty', 'Services']
MODEL_NAME = 'deepvk/RuModernBERT-base'
MODEL_REVISION = '8aee6f818db9070b635a549580dc64dcfa03e39a'
MAX_LENGTH, STRIDE = 512, 128
BATCH_SIZE, ACCUMULATION, EPOCHS = 16, 2, 3
STOP_AFTER_EPOCH = 2  # Две фактические эпохи; LR schedule рассчитан на три, как в scored-запуске.
LR = 3e-5
print('Python:', sys.version)
print('Рабочая папка:', ROOT)

# %% [markdown]
# ## 1. Загрузка и аудит данных
# `chat_id` читается строкой. Отключаем распознавание NA, чтобы текстовые метки
# не превращались в пропуски. Повтор идентификатора сам по себе не означает повтор диалога.

# %%
def load_split(name):
    frame = pd.read_csv(ROOT / 'data' / f'{name}.csv', dtype=str, keep_default_na=False)
    frame['messages'] = frame.payload.map(json.loads)
    for messages in frame.messages:
        assert isinstance(messages, list)
        assert all(type(m['side']) is bool and isinstance(m['text'], str) for m in messages)
    frame['chars'] = frame.messages.map(lambda ms: sum(len(m['text']) for m in ms))
    frame['n_messages'] = frame.messages.map(len)
    return frame

train, val, test = [load_split(s) for s in ['train', 'val', 'test']]
assert val.chat_id.is_unique and test.chat_id.is_unique
assert set(test.vertical) == set(VERTICALS)
audit = pd.concat([f.assign(split=n) for n, f in [('train', train), ('val', val), ('test', test)]])
display(audit.groupby(['split', 'vertical']).agg(n=('chat_id', 'size'), median_chars=('chars', 'median')))
display(train.assign(has_price=train.target.ne('NONE')).groupby('vertical').has_price.agg(['sum', 'mean']))
print('Повторяющихся ID в train:', train.chat_id.duplicated().sum())
display(train.chars.quantile([.5, .9, .95, .99, 1]).to_frame('chars'))
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(12,3.8))
price_rates=train.assign(has_price=train.target.ne('NONE')).groupby('vertical').has_price.mean().reindex(VERTICALS)
price_rates.plot.bar(ax=axes[0],color='#3178ad',rot=0)
axes[0].set(title='Доля диалогов с ценой, train',ylabel='Доля',ylim=(0,1),xlabel='')
axes[1].hist(np.log10(train.chars.clip(lower=1)),bins=45,color='#3178ad',alpha=.8)
axes[1].set(title='Длина диалога, train',xlabel='log10(число символов)',ylabel='Число диалогов')
fig.tight_layout()
plt.show()

def buyer_contains(row):
    return row.target == 'NONE' or any(row.target in m['text'] for m in row.messages if not m['side'])

bad_train = train[~train.apply(buyer_contains, axis=1)]
bad_val = val[~val.apply(buyer_contains, axis=1)]
print('Положительный target не является подстрокой покупателя:', len(bad_train), 'train;', len(bad_val), 'val')
display(bad_train[['chat_id', 'vertical', 'payload', 'target']].head(5))

# %% [markdown]
# ## 2. Метрика и протокол оценки
# Для каждой категории: F1 = 2C / (P + T), где C — точные совпадения ненулевых цен.
# Итог — среднее четырёх F1. Верные NONE не увеличивают F1.
#
# Официальный val заранее делим примерно пополам внутри каждой пары «категория × наличие цены».
# На calibration выбираем эпоху и один общий порог отказа; holdout используется для итогового
# отчёта после выбора. После первой версии эта часть уже была просмотрена. Результат на всём val тоже показываем,
# но он частично использован для настройки. Тестовые метки отсутствуют.

# %%
def metrics(frame, predictions):
    predictions = np.asarray(predictions, dtype=str)
    assert len(frame) == len(predictions)
    records = []
    for vertical in VERTICALS:
        mask = frame.vertical.eq(vertical).to_numpy()
        truth, pred = frame.target.to_numpy()[mask], predictions[mask]
        p, t = int((pred != 'NONE').sum()), int((truth != 'NONE').sum())
        c = int(((pred == truth) & (truth != 'NONE')).sum())
        records.append(dict(vertical=vertical, n=int(mask.sum()), P=p, T=t, C=c,
                            precision=c/p if p else 0., recall=c/t if t else 0.,
                            f1=2*c/(p+t) if p+t else 0.))
    table = pd.DataFrame(records).set_index('vertical')
    return float(table.f1.mean()), table

# Проверка формулы: неправильная ненулевая цена увеличивает и P, и T.
example=pd.DataFrame({'vertical':['Goods']*5,'target':['13 тысяч','NONE','8.5к','шесть сотен','NONE']})
_,example_table=metrics(example,['13 тысяч','1 лям','8к','NONE','NONE'])
assert np.isclose(example_table.loc['Goods','f1'],1/3)

# Разбиение первой версии было создано seed=42, независимо от seed обучения 2026.
rng = np.random.default_rng(42)
calibration_indices = []
for _, group in val.groupby(['vertical', val.target.ne('NONE')]):
    ids = group.index.to_numpy().copy()
    rng.shuffle(ids)
    calibration_indices.extend(ids[:len(ids)//2])
calibration_indices = np.sort(calibration_indices)
holdout_indices = np.setdiff1d(np.arange(len(val)), calibration_indices)
np.savez(ART/'validation_split.npz',calibration=calibration_indices,holdout=holdout_indices)
print('calibration:',len(calibration_indices),'; контрольная часть:',len(holdout_indices))

# %% [markdown]
# ## 3. Baseline на правилах
# Ищем числа с денежными суффиксами только в репликах покупателя. Требуем контекст
# предложения или бюджета, отсекаем явные скидки, доставку и доплату.
# Для сравнения сумм используем отдельную нормализацию; возвращаем исходный фрагмент.
# Это намеренно простой baseline: словесные цены, неявные разряды и сложные переговоры
# требуют модели. Нельзя считать любое самое большое число ценой покупки.

# %%
MONEY = re.compile(r'(?<![\w\d])\d+(?:(?:[ \u00a0]\d{3})+|[.,]\d+)?(?:[ \u00a0]*(?:тыс(?:яч(?:и|у)?)?\.?|млн\.?|миллион(?:а|ов)?|лям(?:а|ов)?|[кk]|руб(?:лей|ля)?\.?|[р₽$€]))?(?!\w)', re.I)
OFFER = re.compile(r'забер|возьм|купл|готов|бюджет|максимум|рассчитыва|предлож|отдад|устроит|за\s*\d|до\s*\d|по\s*\d', re.I)
EXCLUDE = re.compile(r'скидк|сброс|скине|доставк|доплат|пробег|километр|\bкм\b', re.I)

def numeric_value(text):
    text = text.lower().replace('\u00a0', '').replace(' ', '')
    match = re.search(r'\d[\d.,]*', text)
    if not match:
        return -1
    num = match.group()
    if re.fullmatch(r'\d{1,3}(?:[.,]\d{3})+', num):
        num = num.replace('.', '').replace(',', '')
    else:
        num = num.replace(',', '.')
    try:
        value = float(num)
    except ValueError:
        return -1
    suffix = text[match.end():]
    if re.match(r'млн|миллион|лям', suffix): value *= 1e6
    elif re.match(r'тыс|[кk]', suffix): value *= 1e3
    return value

def baseline(messages):
    candidates = []
    for message in messages:
        text = message['text']
        if message['side'] or not OFFER.search(text):
            continue
        for match in MONEY.finditer(text):
            context = text[max(0, match.start()-22):min(len(text), match.end()+22)]
            if EXCLUDE.search(context):
                continue
            span = match.group().strip()
            candidates.append((numeric_value(span), span))
    return max(candidates, key=lambda x:x[0])[1] if candidates else 'NONE'

baseline_val = val.messages.map(baseline).to_numpy()
baseline_macro, baseline_table = metrics(val, baseline_val)
print(f'Baseline: macro-F1 на всём val = {baseline_macro:.6f}')
display(baseline_table)

# %% [markdown]
# ## 4. Подготовка контекста и обучающих окон
# Метки ролей и категория входят в контекст. Символьные координаты сохраняют исходный текст.
# Удаляем точные повторы и противоречивые метки одного и того же диалога; исключаем из train
# тексты, встречающиеся в val. Валидацию не исправляем и не фильтруем.
# Неизвлекаемые обучающие ответы исключаем, а не превращаем в ложные NONE.
#
# Для длинных диалогов используем перекрывающиеся окна. В положительном диалоге окно
# без целевого фрагмента получает NONE. При повторении одинаковой суммы выбираем вхождение
# с наиболее точными границами, избегая совпадений внутри более длинного числа.

# %%
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(min(6, os.cpu_count() or 1))
assert torch.cuda.is_available(), 'Для этого запуска требуется CUDA GPU'
DEVICE = torch.device('cuda')
print('PyTorch:', torch.__version__, '; CUDA:', torch.version.cuda)
print('GPU:', torch.cuda.get_device_name(), '; VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory/2**30, 2))
torch.backends.cuda.matmul.allow_tf32 = True
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
print('Mixed precision:', DTYPE)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, use_fast=True)
assert tokenizer.is_fast

train_clean = train.drop_duplicates(['vertical', 'payload', 'target']).copy()
conflicting = train_clean.groupby(['vertical', 'payload']).target.transform('nunique').gt(1)
print('Строк с конфликтующими метками одного текста:', int(conflicting.sum()))
train_clean = train_clean[~conflicting]
train_clean = train_clean[~train_clean.payload.isin(set(val.payload))]
train_clean = train_clean[train_clean.apply(buyer_contains, axis=1)].reset_index(drop=True)
print('Обучение: осталось', len(train_clean), 'из', len(train))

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

train_features, train_contexts = build_features(train_clean, training=True)
service_positive=[f for f in train_features if f['vertical']=='Services' and f['start']!=0]
train_features=train_features+service_positive*2
print('Положительных окон Services:',len(service_positive),'; после oversampling окон всего:',len(train_features))
val_features, val_contexts = build_features(val)
test_features, test_contexts = build_features(test)

# %% [markdown]
# ## 5. Модель и обучение
# RuModernBERT с двумя головами начала/конца ответа. Позиция CLS означает отсутствие ответа.
# Логиты продавца и служебных маркеров маскируются; допустимый ответ лежит внутри одной
# реплики покупателя. Модель обучается извлекать итоговую максимальную приемлемую цену,
# а не просто последнее число. Положительные и отрицательные примеры берём из разметки.
#
# Используем AMP, gradient checkpointing, динамический padding и накопление градиента.
# Примеры взвешены обратно частоте категории, поскольку метрика — macro-F1.
# Оптимизатор и scheduler обновляются после полного накопления либо последнего неполного batch.

# %%
class FeatureDataset(Dataset):
    def __init__(self, features): self.features = features
    def __len__(self): return len(self.features)
    def __getitem__(self, i): return self.features[i]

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

vertical_counts = Counter(f['vertical'] for f in train_features)

class BucketSampler(Sampler):
    def __init__(self, features, batch_size, seed):
        self.features, self.batch_size, self.seed = features,batch_size,seed
    def __iter__(self):
        rng = random.Random(self.seed)
        ids = list(range(len(self.features)))
        rng.shuffle(ids)
        batches = []
        for start in range(0,len(ids),512):
            block = sorted(ids[start:start+512],key=lambda i:len(self.features[i]['input_ids']))
            batches.extend(block[i:i+self.batch_size] for i in range(0,len(block),self.batch_size))
        rng.shuffle(batches)
        yield from batches
    def __len__(self):
        return sum(math.ceil(min(512,len(self.features)-i)/self.batch_size) for i in range(0,len(self.features),512))

model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, attn_implementation='sdpa', reference_compile=False).to(DEVICE)
model.gradient_checkpointing_enable()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
steps_per_epoch = math.ceil(len(BucketSampler(train_features,BATCH_SIZE,SEED))/ACCUMULATION)
total_steps = EPOCHS*steps_per_epoch
warmup_steps = max(1,int(.06*total_steps))
def lr_factor(step):
    return min((step+1)/warmup_steps, max(0.,(total_steps-step)/max(1,total_steps-warmup_steps)))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
scaler = torch.amp.GradScaler('cuda', enabled=DTYPE==torch.float16)
criterion = torch.nn.CrossEntropyLoss(reduction='none')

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

def apply_threshold(answers,margins,threshold):
    return np.where(margins>threshold,answers,'NONE')

def choose_threshold(frame, answers, margins):
    # Один порог на все категории — меньше параметров на небольшой calibration.
    valid=margins[np.isfinite(margins)&(margins>-1e8)]
    if not len(valid): raise FloatingPointError('Нет конечных QA margins; модель не прошла проверку.')
    thresholds = np.unique(np.r_[np.linspace(-8,8,65),np.quantile(valid,np.linspace(0,1,81))])
    scores = [metrics(frame,apply_threshold(answers,margins,t))[0] for t in thresholds]
    best = max(range(len(scores)),key=lambda i:(scores[i],-abs(thresholds[i])))
    return float(thresholds[best]),float(scores[best])

history=[]
best_calibration=-1
training_started=time.time()
resume_epoch,resume_step,resume_loss=0,0,0.
resume_path=ART/'last_training.pt'
if resume_path.exists():
    state=torch.load(resume_path,map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    scaler.load_state_dict(state['scaler'])
    resume_epoch,resume_step,resume_loss=state['epoch'],state['next_step'],state['running_loss']
    history,best_calibration=state['history'],state['best_calibration']
    torch.set_rng_state(state['rng_cpu'])
    torch.cuda.set_rng_state_all(state['rng_cuda'])
    print('Продолжение: эпоха',resume_epoch+1,'batch',resume_step,flush=True)
    del state
for epoch in range(resume_epoch,EPOCHS):
    model.train()
    sampler = BucketSampler(train_features,BATCH_SIZE,SEED+epoch)
    loader = DataLoader(FeatureDataset(train_features),batch_sampler=sampler,collate_fn=collate,num_workers=0)
    optimizer.zero_grad(set_to_none=True)
    running_loss = resume_loss if epoch==resume_epoch else 0.
    epoch_started = time.time()
    for step,batch in enumerate(loader):
        if epoch==resume_epoch and step<resume_step: continue
        inputs={k:batch[k].to(DEVICE) for k in ['input_ids','attention_mask']}
        allowed=batch['allowed'].to(DEVICE)
        with torch.autocast('cuda',dtype=DTYPE):
            output=model(**inputs)
            sl=output.start_logits.float().masked_fill(~allowed,-1e4)
            el=output.end_logits.float().masked_fill(~allowed,-1e4)
            pairs=batch['pairs'].to(DEVICE)
            pair_mask=batch['pair_mask'].to(DEVICE)
            pair_logp=sl.log_softmax(-1).gather(1,pairs[:,:,0])+el.log_softmax(-1).gather(1,pairs[:,:,1])
            losses=-torch.logsumexp(pair_logp.masked_fill(~pair_mask,-1e4),dim=1)/2
            weights=batch['weight'].to(DEVICE)
            loss=(losses*weights).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Неконечный loss: epoch={epoch+1}, batch={step+1}. Последний checkpoint сохранён отдельно.')
        running_loss += float(loss.detach())
        # Последняя группа может содержать меньше ACCUMULATION микробатчей.
        group_size=min(ACCUMULATION,len(loader)-(step//ACCUMULATION)*ACCUMULATION)
        assert group_size>0, (step,len(loader),group_size)
        scaler.scale(loss/group_size).backward()
        if (step+1)%ACCUMULATION==0 or step+1==len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if (step+1)%400==0 or step+1==len(loader):
            checkpoint=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),epoch=epoch,
                next_step=step+1,running_loss=running_loss,history=history,best_calibration=best_calibration,
                rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all())
            torch.save(checkpoint,ART/'last_training.tmp')
            (ART/'last_training.tmp').replace(ART/'last_training.pt')
            del checkpoint
        if step==0 or (step+1)%200==0:
            print(f'epoch {epoch+1}/{EPOCHS}, batch {step+1}/{len(loader)}, loss {running_loss/(step+1):.4f}, minutes {(time.time()-epoch_started)/60:.1f}',flush=True)
    answers,margins=predict_raw(val_features,val_contexts)
    threshold,cal_score=choose_threshold(val.iloc[calibration_indices],answers[calibration_indices],margins[calibration_indices])
    record=dict(epoch=epoch+1,loss=running_loss/len(loader),calibration_macro_f1=cal_score,
                threshold=threshold,minutes=(time.time()-epoch_started)/60)
    history.append(record)
    print('EPOCH RESULT',json.dumps(record),flush=True)
    if cal_score>best_calibration:
        best_calibration=cal_score
        torch.save(model.state_dict(),ART/'best_model.pt')
        np.savez(ART/'best_val_raw.npz',answers=answers,margins=margins)
        (ART/'best_config.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    (ART/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    resume_step,resume_loss=0,0.
    stop_file=ART/'stop_after_epoch'
    stop_at = int(stop_file.read_text().strip()) if stop_file.exists() else STOP_AFTER_EPOCH
    if epoch+1>=stop_at:
        print('Завершение обучения после эпохи',epoch+1,flush=True)
        break
print('Время обучения, мин:',round((time.time()-training_started)/60,2))
print('Пиковая выделенная GPU память, GB:',round(torch.cuda.max_memory_allocated()/2**30,3))
display(pd.DataFrame(history))
fig,axes=plt.subplots(1,2,figsize=(10,3.5))
axes[0].plot([h['epoch'] for h in history],[h['loss'] for h in history],marker='o')
axes[0].set(title='Обучение',xlabel='Эпоха',ylabel='Средний loss')
axes[1].plot([h['epoch'] for h in history],[h['calibration_macro_f1'] for h in history],marker='o')
axes[1].set(title='Calibration',xlabel='Эпоха',ylabel='Macro-F1')
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Итоговая оценка и ошибки
# Порог и эпоха этой версии выбираются по calibration; контрольная часть уже была просмотрена ранее.
# Все спорные метки val остаются в расчёте официальной метрики.
# Текст ответа не нормализуется, так как проверка посимвольная.

# %%
best_config=json.loads((ART/'best_config.json').read_text(encoding='utf-8'))
raw=np.load(ART/'best_val_raw.npz')
val_predictions=apply_threshold(raw['answers'],raw['margins'],best_config['threshold'])
reports={}
report_tables=[]
for name,indices in [('calibration',calibration_indices),('holdout',holdout_indices),('val_full',np.arange(len(val)))]:
    score,table=metrics(val.iloc[indices],val_predictions[indices])
    base_score,base_table=metrics(val.iloc[indices],baseline_val[indices])
    reports[name]=dict(macro_f1=score,baseline_macro_f1=base_score,by_vertical=table.reset_index().to_dict('records'))
    report_tables.append(table.reset_index().assign(split=name))
    print(f'{name}: RuModernBERT macro-F1={score:.6f}; baseline={base_score:.6f}')
    display(table)
results=dict(model=MODEL_NAME,revision=MODEL_REVISION,seed=SEED,best_config=best_config,reports=reports,
             gpu=torch.cuda.get_device_name(),peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30,
             training_minutes=(time.time()-training_started)/60,train_rows=len(train_clean))
(ART/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
pd.concat(report_tables).to_csv(ART/'metrics_by_vertical.csv',index=False)
val_result=val[['chat_id','vertical','payload','target']].copy()
val_result['prediction']=val_predictions
val_result['margin']=raw['margins']
val_result['split']=np.where(np.isin(np.arange(len(val)),calibration_indices),'calibration','holdout')
val_result['correct']=val_result.target.eq(val_result.prediction)
val_result['error_type']=np.select([
    val_result.correct,val_result.target.eq('NONE'),val_result.prediction.eq('NONE')],
    ['correct','false_positive','false_negative'],default='wrong_span')
val_result.to_csv(ART/'val_predictions.csv',index=False)
display(pd.crosstab(val_result.vertical,val_result.error_type))
_,holdout_model=metrics(val.iloc[holdout_indices],val_predictions[holdout_indices])
_,holdout_base=metrics(val.iloc[holdout_indices],baseline_val[holdout_indices])
comparison=pd.DataFrame({'Rules':holdout_base.f1,'RuModernBERT':holdout_model.f1})
ax=comparison.plot.bar(figsize=(9,4),rot=0,color=['#aab7c4','#3178ad'])
ax.set(title='Контрольная часть val: exact-match F1',ylabel='F1',xlabel='',ylim=(0,1))
plt.tight_layout()
plt.show()
errors=val_result[~val_result.correct]
display(errors.groupby('vertical',group_keys=False).head(3)[['vertical','payload','target','prediction','error_type']])

# %% [markdown]
# ## 7. Предсказания теста и проверка формата
# Используем выбранный по calibration checkpoint без дообучения на val, чтобы сабмит
# соответствовал измеренному решению. `to_csv` автоматически экранирует запятые в цене.
# Повторно читаем файл и проверяем строки, ID, отсутствие пустых ответов и происхождение цен.

# %%
model.load_state_dict(torch.load(ART/'best_model.pt',map_location='cpu',weights_only=True))
test_answers,test_margins=predict_raw(test_features,test_contexts)
test_predictions=apply_threshold(test_answers,test_margins,best_config['threshold'])
submission=pd.DataFrame({'chat_id':test.chat_id.to_numpy(),'target_price':test_predictions})
submission.to_csv(ROOT/'answer_v2.csv',index=False,encoding='utf-8')
submission.to_csv(ROOT/'answer.csv',index=False,encoding='utf-8')
check=pd.read_csv(ROOT/'answer_v2.csv',dtype=str,keep_default_na=False)
assert list(check.columns)==['chat_id','target_price']
assert len(check)==len(test)==3349
assert check.chat_id.is_unique and set(check.chat_id)==set(test.chat_id)
assert check.target_price.ne('').all()
assert check.target_price.tolist()==submission.target_price.tolist()
for row,pred in zip(test.itertuples(),test_predictions):
    assert pred=='NONE' or any(pred in m['text'] for m in row.messages if not m['side'])
assert check.target_price.eq(check.target_price.str.strip()).all()
print('answer.csv: формат проверен;',len(check),'строк')
display(submission.head(12))
display(test.assign(has_prediction=test_predictions!='NONE').groupby('vertical').has_prediction.agg(['sum','mean']))
tokenizer.save_pretrained(ART/'tokenizer')
manifest={name:hashlib.sha256((ROOT/'data'/f'{name}.csv').read_bytes()).hexdigest() for name in ['train','val','test']}
manifest['answer_v2.csv']=hashlib.sha256((ROOT/'answer_v2.csv').read_bytes()).hexdigest()
(ART/'sha256.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Выбранная эпоха:',best_config['epoch'],'; threshold:',best_config['threshold'])
print('Контрольная часть val macro-F1 (просмотрена ранее):',reports['holdout']['macro_f1'])
print('Полный val macro-F1 (часть использована для настройки):',reports['val_full']['macro_f1'])


# %% [markdown]
# ## Воспроизведение результата
#
# Текущая лучшая версия получила **macro-F1 0.87936** во внешнем проверяющем сервисе
# (результат предоставлен пользователем). Используются RuModernBERT-base, checkpoint второй
# эпохи и порог -2.5. LR schedule рассчитан на три эпохи, фактически выполняются две.
#
# Полный запуск — `python reproduce.py`. Предсказание из локального checkpoint —
# `python predict_submission.py`. Метрики, история, веса и answer.csv создаются локально
# после запуска и не входят в опубликованную версию репозитория.
#
# Calibration используется для выбора эпохи и порога. Контрольная часть уже была просмотрена
# при разработке этой версии и не является новым независимым holdout. Ответ извлекается
# из сообщения покупателя; сохраняются исходные символы и внутренние пробелы.
