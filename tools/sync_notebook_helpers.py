"""Copy the project modules of ``src/web_traffic/`` into the notebook as "Helper code" cells.

The notebook is the only deliverable, so it must run on its own. The package in
``src/web_traffic/`` remains the place where the code is developed and documented; this
script turns each module into two notebook cells, in dependency order, right after the
``## Helper code`` heading:

* a markdown cell with the module name and its docstring;
* a code cell with the module source, without its docstring, ``__future__`` import and
  relative imports (all modules share the notebook namespace).

Generated cells carry the ``helpers`` tag, so running the script again replaces them.
Run it after any change in ``src/``::

    uv run python tools/sync_notebook_helpers.py
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "web_traffic"
NOTEBOOK = ROOT / "web_traffic.ipynb"
HEADING = "## Helper code"
TAG = "helpers"
#: Modules in dependency order (each one only uses names defined above it).
MODULES = ("config", "archive", "series", "cleaning", "experiment", "analysis", "diagnostics",
           "baselines", "models", "evaluation", "neural", "plots")


def module_cells(name: str) -> tuple[dict, dict]:
    """Build the markdown and code cells of one module.

    Args:
        name: Module name inside ``src/web_traffic``.

    Returns:
        ``(markdown_cell, code_cell)`` in nbformat 4 JSON structure.

    Raises:
        ValueError: If the module has no docstring.
    """
    source = (PACKAGE / f"{name}.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    docstring = ast.get_docstring(tree)
    if docstring is None:
        raise ValueError(f"Module {name} has no docstring")
    drop: set[int] = set(range(tree.body[0].lineno, tree.body[0].end_lineno + 1))
    for node in tree.body:
        is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        is_relative = isinstance(node, ast.ImportFrom) and node.level > 0
        if is_future or is_relative:
            drop.update(range(node.lineno, node.end_lineno + 1))
    kept = [line for number, line in enumerate(source.splitlines(), start=1) if number not in drop]
    code = "\n".join(kept).strip("\n")
    while "\n\n\n\n" in code:
        code = code.replace("\n\n\n\n", "\n\n\n")
    text = f"### `{name}.py`\n\n{inspect.cleandoc(docstring)}"
    metadata = {"tags": [TAG]}
    markdown = {"cell_type": "markdown", "id": f"helpers-{name}-doc", "metadata": metadata,
                "source": text.splitlines(keepends=True)}
    code_cell = {"cell_type": "code", "execution_count": None, "id": f"helpers-{name}-code",
                 "metadata": metadata, "outputs": [], "source": code.splitlines(keepends=True)}
    return markdown, code_cell


def sync(notebook_path: Path = NOTEBOOK) -> int:
    """Replace the generated helper cells of the notebook with the current module sources.

    Args:
        notebook_path: Notebook to update.

    Returns:
        Number of generated cells.

    Raises:
        ValueError: If the ``## Helper code`` heading is missing.
    """
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if TAG not in cell.get("metadata", {}).get("tags", [])]
    headings = [i for i, cell in enumerate(cells)
                if cell["cell_type"] == "markdown" and "".join(cell["source"]).startswith(HEADING)]
    if len(headings) != 1:
        raise ValueError(f"Expected exactly one '{HEADING}' markdown cell, found {len(headings)}")
    generated = [cell for name in MODULES for cell in module_cells(name)]
    notebook["cells"] = cells[: headings[0] + 1] + generated + cells[headings[0] + 1:]
    notebook_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return len(generated)


if __name__ == "__main__":
    print(f"Wrote {sync()} helper cells into {NOTEBOOK.name}")
