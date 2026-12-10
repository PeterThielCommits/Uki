"""python-docx / pypdf are the optional `docs` extra: without them chats and notes must still import, and a PDF or
DOCX becomes E_UNSUPPORTED instead of crashing the import of the whole ingest package (found on Kaggle)."""

import subprocess
import sys

CODE = r"""
import sys
sys.modules["docx"] = None   # make `import docx` / `import pypdf` fail as if the extra were not installed
sys.modules["pypdf"] = None
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
ctx = ImportContext(owner_id="o", source_uri="test://x")
txt = import_bytes("n.txt", "Сәлем, бүгін жақсы күн.".encode(), ctx)
pdf = import_bytes("a.pdf", b"%PDF-1.4", ctx)
docx = import_bytes("a.docx", b"PK", ctx)
print(len(txt.records), [i.code.value for i in pdf.issues], [i.code.value for i in docx.issues])
"""


def test_ingest_works_without_the_docs_extra() -> None:
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr[-800:]
    assert r.stdout.split() == ["1", "['E_UNSUPPORTED']", "['E_UNSUPPORTED']"], r.stdout
