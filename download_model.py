"""Скачивание только весов и токенизатора, без отправки данных диалогов."""
import os, json, sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.environ['HF_HOME']=str(root/'.cache'/'huggingface')
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import HfApi, snapshot_download
repo=sys.argv[1] if len(sys.argv)>1 else 'deepvk/RuModernBERT-base'
revision=sys.argv[2] if len(sys.argv)>2 else '8aee6f818db9070b635a549580dc64dcfa03e39a'
destination=sys.argv[3] if len(sys.argv)>3 else 'artifacts_v2'
info=HfApi().model_info(repo,revision=revision)
files={s.rfilename for s in info.siblings}
weight='model.safetensors' if 'model.safetensors' in files else 'pytorch_model.bin'
print('Revision:',info.sha,'; weights:',weight,flush=True)
path=snapshot_download(repo,revision=info.sha,allow_patterns=[weight,'config.json','vocab.txt','vocab.json','merges.txt','tokenizer.json','tokenizer_config.json','special_tokens_map.json'])
(root/destination).mkdir(exist_ok=True)
(root/destination/'model_revision.json').write_text(json.dumps({'repo':repo,'revision':info.sha,'snapshot':str(path)},indent=2),encoding='utf-8')
print('Downloaded:',path,flush=True)
