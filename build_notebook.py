"""Сборка воспроизводимого ноутбука из читаемого исходника с разделителями ячеек."""
from pathlib import Path
import sys
import nbformat

root = Path(__file__).resolve().parent
source = (root / (sys.argv[1] if len(sys.argv)>1 else 'improved_source.py')).read_text(encoding='utf-8')
cells = []
for block in source.split('# %%'):
    if not block.strip():
        continue
    if block.startswith(' [markdown]'):
        lines = block.splitlines()[1:]
        text = '\n'.join(line[2:] if line.startswith('# ') else line[1:] if line.startswith('#') else line for line in lines).strip()
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(block.strip()))
nb = nbformat.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name':'python3', 'display_name':'Python (avito venv)', 'language':'python'},
    'language_info': {'name':'python', 'version':'3.14.5'},
})
nbformat.write(nb, root / (sys.argv[2] if len(sys.argv)>2 else 'improved_solution.ipynb'))
print(f'Notebook created: {len(cells)} cells')
