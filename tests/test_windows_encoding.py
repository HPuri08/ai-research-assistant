"""Windows reads files as cp1252 by default. Simulate a non-UTF-8 default encoding in a subprocess."""

import os
import subprocess
import sys


def test_storage_reads_utf8_regardless_of_system_encoding(tmp_path):
    code = """
import locale
from research_assistant.models import Paper
from research_assistant.storage import load_paper_meta, save_paper_meta
assert locale.getpreferredencoding(False).lower() not in ("utf-8", "utf8"), locale.getpreferredencoding(False)
save_paper_meta(Paper(paper_id="arxiv:2106.09685", title="LoRA — Low-Rank Adaptation", authors=["Zoë Müller", "José Núñez"]))
assert load_paper_meta("arxiv:2106.09685").authors == ["Zoë Müller", "José Núñez"]
print("ok")
"""
    env = {**os.environ, "DATA_DIR": str(tmp_path), "PYTHONUTF8": "0", "LC_ALL": "C", "LANG": "C",
           "PYTHONCOERCECLOCALE": "0"}
    script = tmp_path / "check.py"
    script.write_text(code, encoding="utf-8")  # Python source files are always read as UTF-8
    out = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "ok"
