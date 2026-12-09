import pytest

from uki.core.licenses import classify, model_zone


@pytest.mark.parametrize(("lic", "zone"), [
    ("MIT", "green"), ("MIT License", "green"), ("Apache-2.0", "green"), ("Apache Software License", "green"),
    ("BSD-3-Clause", "green"), ("BSD License", "green"), ("ISC", "green"), ("PSF-2.0", "green"),
    ("MPL-2.0", "yellow"), ("LGPL-3.0", "yellow"), ("Apache-2.0 OR BSD-3-Clause", "green"),
    ("GPL-3.0", "red"), ("AGPL-3.0", "red"), ("CC-BY-NC-4.0", "red"), ("UNKNOWN", "yellow"),
    ("MIT; MIT License", "green"), ("GNU General Public License v3", "red"), ("BSL-1.0", "green"), ("Boost Software License 1.0", "green"),
    ("Business Source License 1.1", "red"), ("MIT AND GPL-3.0", "red"), ("Apache-2.0 AND BSD-3-Clause AND ISC", "green"),
    ("Apache-2.0 AND LGPL-2.1", "yellow"), ("BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", "green"),
])  # fmt: skip
def test_classify(lic: str, zone: str) -> None:
    assert classify(lic) == zone


def test_model_zones() -> None:
    assert model_zone("apache-2.0") == "green" and model_zone("mit") == "green"
    for yellow in ("gemma", "llama3.2", "other"):
        assert model_zone(yellow) == "yellow"
    assert model_zone("cc-by-nc-4.0") == "red"


@pytest.mark.parametrize(("lic", "zone"), [
    # PyPI trove classifier wording for LGPL: "lesser" precedes "general public license"
    ("GNU Lesser General Public License v3 (LGPLv3)", "yellow"),
    ("GNU Lesser General Public License v2 or later (LGPLv2+)", "yellow"),
    # SPDX operators are case-insensitive in practice (PEP 639 metadata, hand-written fields)
    ("MIT and LGPL-2.1", "yellow"), ("Apache-2.0 and MPL-2.0", "yellow"), ("MIT And GPL-3.0", "red"),
    ("MIT and Apache-2.0", "green"),
])  # fmt: skip
def test_classify_real_world_spellings(lic: str, zone: str) -> None:
    assert classify(lic) == zone


@pytest.mark.parametrize(("key", "zone"), [
    ("gpl-3.0", "red"), ("agpl-3.0", "red"), ("gpl-2.0", "red"), ("lgpl-3.0", "yellow"),
    ("cc-by-nc-sa-4.0", "red"), ("cc-by-nc-nd-4.0", "red"), ("ncsa", "green"), ("bsd-3-clause-clear", "green"),
])  # fmt: skip
def test_model_zone_copyleft_and_tokens(key: str, zone: str) -> None:
    assert model_zone(key) == zone
