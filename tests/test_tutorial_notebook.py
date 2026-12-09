import json
import shutil
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_tutorial_notebook_runs(tmp_path, monkeypatch):
    # Code cells are plain Python, so run them in order without a Jupyter kernel.
    shutil.copytree(EXAMPLES / "sample_corpus", tmp_path / "sample_corpus")
    monkeypatch.chdir(tmp_path)
    notebook = json.loads((EXAMPLES / "tutorial.ipynb").read_text(encoding="utf-8"))
    namespace: dict = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), "tutorial.ipynb", "exec"), namespace)

    assert namespace["result"].stats.total_chunks == 6
    assert (tmp_path / "tutorial_chunks.jsonl").is_file()
