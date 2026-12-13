"""Выполняет ноутбук в venv, сохраняет вывод после каждой ячейки и печатает прогресс."""
import sys, time, json, os
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

sys.stdout.reconfigure(encoding='utf-8')
root = Path(__file__).resolve().parent
os.environ['JUPYTER_RUNTIME_DIR']=str(root/'.cache'/'jupyter_runtime')
os.environ['IPYTHONDIR']=str(root/'.cache'/'ipython')
Path(os.environ['JUPYTER_RUNTIME_DIR']).mkdir(parents=True,exist_ok=True)
Path(os.environ['IPYTHONDIR']).mkdir(parents=True,exist_ok=True)
kernel_dir = root / '.kernels' / 'avito'
kernel_dir.mkdir(parents=True, exist_ok=True)
(kernel_dir / 'kernel.json').write_text(json.dumps({
    'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
    'display_name':'Python (avito venv)','language':'python',
    'env':{'PYTHONIOENCODING':'utf-8','HF_HOME':str(root/'.cache'/'huggingface'),'HF_HUB_DISABLE_XET':'1','HF_HUB_OFFLINE':'1','IPYTHONDIR':str(root/'.cache'/'ipython')},
}), encoding='utf-8')
manager = KernelManager(kernel_name='avito', kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(root/'.kernels')]))
path = root / (sys.argv[1] if len(sys.argv)>1 else 'improved_solution.ipynb')
nb = nbformat.read(path,as_version=4)

class StreamingClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg['msg_type']=='stream':
            print(msg['content']['text'],end='',flush=True)
        return super().process_message(msg,cell,cell_index)

client = StreamingClient(nb,km=manager,timeout=None,resources={'metadata':{'path':str(root)}},record_timing=True)
try:
    with client.setup_kernel():
        for i,cell in enumerate(nb.cells):
            if cell.cell_type!='code': continue
            started=time.time()
            print(f'\nCELL {i+1}/{len(nb.cells)} START',flush=True)
            client.execute_cell(cell,i)
            nbformat.write(nb,path)
            print(f'CELL {i+1} DONE in {time.time()-started:.1f}s',flush=True)
finally:
    nbformat.write(nb,path)
