import io
import json
import zipfile
from pathlib import Path

import pytest

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


@pytest.fixture
def tg_export() -> dict:
    return {
        "name": "Test chat",
        "type": "personal_chat",
        "id": 1,
        "messages": [
            {"id": 1, "type": "message", "date": "2026-01-05T10:00:00", "date_unixtime": "1767607200",
             "from": "Me", "from_id": "user1", "text": "Сәлем! Қалайсың? ә ғ қ ң ө ұ ү һ і"},
            {"id": 2, "type": "message", "date": "2026-01-05T10:01:00", "date_unixtime": "1767607260",
             "from": "Aigerim", "from_id": "user2", "reply_to_message_id": 1,
             "text": ["мой номер ", {"type": "phone", "text": "+7 701 123 45 67"}, " 👍"]},
            {"id": 3, "type": "service", "date": "2026-01-05T10:02:00", "actor": "Me", "action": "pin_message"},
            {"id": 4, "type": "message", "date": "2026-01-05T10:03:00", "from": "Me", "from_id": "user1",
             "forwarded_from": "Канал", "text": "Пересланное объявление"},
            {"id": 5, "type": "message", "date": "2026-01-05T10:04:00", "from": "Aigerim", "from_id": "user2",
             "media_type": "sticker", "text": ""},
            {"id": 6, "type": "message", "date": "2026-01-05T10:05:00", "from": "Aigerim", "from_id": "user2",
             "text": ""},
        ],
    }  # fmt: skip


@pytest.fixture
def tg_bytes(tg_export: dict) -> bytes:
    return json.dumps(tg_export, ensure_ascii=False).encode("utf-8")


@pytest.fixture
def docx_bytes() -> bytes:
    import docx

    d = docx.Document()
    d.add_heading("Фотосинтез", level=1)
    d.add_paragraph("Фотосинтез — процесс образования органических веществ.")
    d.add_paragraph("хлорофилл", style="List Bullet")
    table = d.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Термин"
    table.rows[0].cells[1].text = "Мағынасы"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


@pytest.fixture
def pdf_bytes() -> bytes:
    if not Path(FONT).exists():
        pytest.skip("DejaVuSans font not installed")
    pytest.importorskip("reportlab")
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    pdfmetrics.registerFont(TTFont("DejaVu", FONT))
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for page in range(1, 4):
        c.setFont("DejaVu", 10)
        c.drawString(72, 810, "Конспект по биологии")  # running header
        c.setFont("DejaVu", 12)
        c.drawString(72, 700, f"Бет {page}: Фотосинтез — жарықта органикалық заттардың түзілуі.")
        c.drawString(72, 40, str(page))  # page number footer
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def zip_bomb_docx() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", "0" * (60 * 1024 * 1024))
    return buf.getvalue()


@pytest.fixture
def traversal_docx() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../../etc/evil.xml", "x")
    return buf.getvalue()


@pytest.fixture
def tmp_text(tmp_path: Path) -> Path:
    p = tmp_path / "note.md"
    p.write_text(
        "# Тақырып\n\nБірінші абзац.\n\n- пункт один\n- пункт два\n\n## Подзаголовок\nТекст.\n", encoding="utf-8"
    )
    return p
