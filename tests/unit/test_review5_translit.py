"""Review 5: all-caps words stay all-caps in Latin; informal "ye" reads as е."""

import pytest

from uki.lang.translit import cyrl_to_latn, informal_latn_to_cyrl


def test_all_caps_word_stays_all_caps() -> None:
    assert cyrl_to_latn("ЦЕНТР") == "TSENTR"
    assert cyrl_to_latn("Центр") == "Tsentr" and cyrl_to_latn("Ц") == "Ts"


@pytest.mark.parametrize(("latn", "cyrl"), [("Yelena", "Елена"), ("poyezd", "поезд"), ("krasnyye", "красные")])
def test_informal_ye_reads_as_ie(latn: str, cyrl: str) -> None:
    assert informal_latn_to_cyrl(latn) == cyrl
