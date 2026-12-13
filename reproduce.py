"""Полное воспроизведение лучшей версии: download → notebook → answer.csv."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr,'reconfigure'):sys.stderr.reconfigure(encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-download',action='store_true',help='Модель уже есть в локальном HF-кэше.')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    missing=[str(root/'data'/name) for name in ['train.csv','val.csv','test.csv'] if not (root/'data'/name).is_file()]
    if missing:
        parser.error('Положите исходные файлы задачи в data/: '+', '.join(missing))
    def run(*command):
        subprocess.run([sys.executable,*command],cwd=root,check=True)
    if not args.skip_download:
        run('download_model.py')
    run('build_notebook.py')
    run('run_notebook.py')
    with (root/'answer.csv').open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f)
        assert reader.fieldnames==['chat_id','target_price']
        rows=list(reader)
    assert len(rows)==3349 and len({r['chat_id'] for r in rows})==3349
    assert all(r['target_price'] for r in rows)
    print('Готово: answer.csv, 3349 строк. Метрики и checkpoint: artifacts_v2/.')

if __name__=='__main__':
    main()
