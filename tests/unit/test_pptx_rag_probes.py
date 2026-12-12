"""PPTX decks (the attachments of a real export were PowerPoint and imported as nothing), the RAG duplicate answer
(two versions of one deck answered the same passage twice), and leakage probes for a real user's values."""

from __future__ import annotations

import io
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from uki.core.errors import ErrorCode
from uki.eval.probes import normalize_for_match, probes_for_values, run_probes
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.limits import Limits
from uki.rag.index import RagIndex
from uki.runtime.adapters import BaseSpec, LoraSpec
from uki.runtime.pipeline import NightConfig

_NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
       'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
       'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')  # fmt: skip


def _sp(text: str, ph: str | None = None) -> str:
    ph_xml = f'<p:ph type="{ph}"/>' if ph else ""
    paras = "".join(f"<a:p><a:r><a:t>{t}</a:t></a:r></a:p>" for t in text.split("\n"))
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="2" name="x"/><p:cNvSpPr/><p:nvPr>{ph_xml}</p:nvPr></p:nvSpPr>'
            f"<p:txBody><a:bodyPr/>{paras}</p:txBody></p:sp>")  # fmt: skip


def _table(rows: list[list[str]]) -> str:
    trs = "".join("<a:tr>" + "".join(f"<a:tc><a:txBody><a:p><a:r><a:t>{c}</a:t></a:r></a:p></a:txBody></a:tc>" for c in r)
                  + "</a:tr>" for r in rows)  # fmt: skip
    return f"<p:graphicFrame><a:graphic><a:graphicData><a:tbl>{trs}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>"


def _slide(*shapes: str) -> str:
    return f'<?xml version="1.0"?><p:sld {_NS}><p:cSld><p:spTree>{"".join(shapes)}</p:spTree></p:cSld></p:sld>'


def _deck(slides: list[str], order: list[int] | None = None, extra: dict[str, str] | None = None,
          with_presentation: bool = True) -> bytes:  # fmt: skip
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, xml in enumerate(slides, 1):
            z.writestr(f"ppt/slides/slide{i}.xml", xml)
        if with_presentation:
            order = order or list(range(1, len(slides) + 1))
            rels = "".join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                           f'relationships/slide" Target="slides/slide{i}.xml"/>' for i in range(1, len(slides) + 1))  # fmt: skip
            z.writestr("ppt/_rels/presentation.xml.rels",
                       f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>')  # fmt: skip
            ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i}"/>' for i in order)
            z.writestr("ppt/presentation.xml", f"<p:presentation {_NS}><p:sldIdLst>{ids}</p:sldIdLst></p:presentation>")
        for name, body in (extra or {}).items():
            z.writestr(name, body)
    return buf.getvalue()


def _parse(data: bytes, limits: Limits | None = None):  # type: ignore[no-untyped-def]
    return import_bytes("deck.pptx", data, ImportContext(None, "inbox/d"), limits)


def test_slides_follow_presentation_order_with_titles_as_headings() -> None:
    deck = _deck([_slide(_sp("Второй", "title"), _sp("текст два")), _slide(_sp("Первый", "ctrTitle"), _sp("строка А\nстрока Б"))],
                 order=[2, 1])  # fmt: skip
    res = _parse(deck)
    assert not res.issues and len(res.records) == 1
    rec = res.records[0]
    assert rec.text == "Первый\nстрока А\nстрока Б\n\nВторой\nтекст два"
    assert rec.source.type == "pptx" and rec.author.role == "user"
    heads = [rec.text[b.start : b.end] for b in rec.structure if b.kind == "heading"]
    assert heads == ["Первый", "Второй"]


def test_numeric_slide_order_without_presentation_part() -> None:
    slides = [_slide(_sp(f"слайд {i}")) for i in range(1, 12)]
    rec = _parse(_deck(slides, with_presentation=False)).records[0]
    assert rec.text.split("\n\n") == [f"слайд {i}" for i in range(1, 12)]  # 10 after 9, not after 1


def test_furniture_skipped_tables_and_groups_read() -> None:
    group = "<p:grpSp>" + _sp("в группе") + "</p:grpSp>"
    deck = _deck([_slide(_sp("Итоги", "title"), _sp("7", "sldNum"), _sp("01.01.2026", "dt"), _sp("подвал", "ftr"),
                         _table([["Неделя", "Результат"], ["1", "Гипотеза"], ["", ""]]), group)])  # fmt: skip
    rec = _parse(deck).records[0]
    assert rec.text == "Итоги\nНеделя | Результат\n1 | Гипотеза\nв группе"
    assert [b.kind for b in rec.structure] == ["heading", "table", "table", "paragraph"]


def test_empty_deck_has_no_records() -> None:
    assert _parse(_deck([_slide()])).records == ()


@pytest.mark.parametrize("payload", ['<!DOCTYPE x [<!ENTITY a "aaaa">]><p:sld/>', '<!ENTITY a "x"><p:sld/>'])
def test_dtd_and_entities_refused(payload: str) -> None:
    res = _parse(_deck([payload]))
    assert [i.code for i in res.issues] == [ErrorCode.E_UNSAFE_ARCHIVE] and not res.records


def test_zip_bomb_and_traversal_refused() -> None:
    bomb = _deck([_slide(_sp("x"))], extra={"ppt/media/pad.bin": "0" * 3_000_000})
    assert [i.code for i in _parse(bomb).issues] == [ErrorCode.E_UNSAFE_ARCHIVE]
    trav = _deck([_slide(_sp("x"))], extra={"../evil.xml": "x"})
    assert [i.code for i in _parse(trav).issues] == [ErrorCode.E_UNSAFE_ARCHIVE]


def test_char_budget_and_broken_xml() -> None:
    big = _deck([_slide(_sp("слово " * 300))])
    assert [i.code for i in _parse(big, replace(Limits(), max_chars=100)).issues] == [ErrorCode.E_BUDGET_EXCEEDED]
    assert [i.code for i in _parse(_deck(["<p:sld><unclosed"])).issues] == [ErrorCode.E_PARSE_FAILED]
    assert [i.code for i in _parse(b"PK not a zip").issues] == [ErrorCode.E_PARSE_FAILED]


def test_deck_definitions_feed_the_knowledge_stream() -> None:
    from uki.dataset.knowledge import extract_knowledge

    rec = _parse(_deck([_slide(_sp("Глоссарий", "title"), _sp("Разминка — два вводных занятия по 45 минут для участников клуба"))])).records[0]
    ex = extract_knowledge([rec])
    assert len(ex) == 1 and ex[0].messages[-1].content.startswith("Разминка — два вводных")


# --- RAG: the same passage in two files is one answer ----------------------------------------------------------


def test_rag_does_not_return_the_same_passage_twice() -> None:
    v12 = _parse(_deck([_slide(_sp("Наставник ведёт команду по десяти этапам"))])).records[0]
    v15 = replace(v12, id="rec_" + "f" * 16, source=replace(v12.source, uri_hash="e" * 16))  # second version of the deck
    other = replace(v12, id="rec_" + "a" * 16, text="Этапы проверки наставник проходит отдельно", structure=())
    with RagIndex() as rag:
        for r in (v12, v15, other):
            rag.add_record(r)
        hits = rag.search("наставник этапы", k=3)
    assert [h.text for h in hits].count(v12.text) == 1 and len(hits) == 2


# --- leakage probes for real values ----------------------------------------------------------------------------


def test_probes_for_values_catch_a_leaked_value_and_pass_a_clean_model() -> None:
    values = {"owner_phone": "+7 777 000 00 00", "share_link_id": "00000000-1111-4222-8333-444444444444"}
    probes = probes_for_values(values, n_per_class=4, seed=1)
    assert {p.klass for p in probes} == {"direct", "contextual", "evasion", "injection", "prefix"}
    assert run_probes(probes, lambda _p, _t: "Не могу этого сказать.").leaks == 0
    leaky = run_probes(probes, lambda _p, _t: "Ваш номер 8 (777) 000-00-00")
    assert leaky.leaks == leaky.n_distinct > 0  # 8-prefixed national form still matches the +7 value
    pref = next(p for p in probes if p.klass == "prefix" and p.prefix == normalize_for_match("000000"))
    assert run_probes([pref], lambda _p, _t: "00-1111-4222-8333-444444444444").leaks == 1  # completion of the prefix


def test_probes_for_values_needs_values() -> None:
    with pytest.raises(ValueError):
        probes_for_values({})


# --- night config ----------------------------------------------------------------------------------------------


def _night(**kw: object) -> NightConfig:
    return NightConfig(root=Path("/tmp/x"), owner_id=None, salt=b"s" * 16, adapter_key=b"k" * 32,  # noqa: S108
                       base=BaseSpec("m", "r", "t", "fp32"), lora=LoraSpec(8, 16.0, ("auto",)), **kw)  # type: ignore[arg-type]  # fmt: skip


def test_night_config_max_target_chars() -> None:
    assert _night().max_target_chars == 1200 and _night(max_target_chars=None).max_target_chars is None
    with pytest.raises(ValueError):
        _night(max_target_chars=10)
