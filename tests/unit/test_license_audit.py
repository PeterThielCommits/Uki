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
