from baboons.symbols import (
    ARPA,
    KHMER,
    MASK,
    PUNCT,
    SYMBOLS,
    TABLE,
    english_ipa,
    to_ids,
    to_symbols,
)


def test_every_symbol_is_pretrained():
    used = "".join([*KHMER.values(), *PUNCT.values(), *ARPA.values(), "əɚˈˌ"])
    assert set(used) <= SYMBOLS
    assert MASK not in used


def test_khmer_spelling_is_not_lost():
    assert len(set(KHMER.values())) == len(KHMER)


def test_english_is_ipa_and_khmer_stays_apart():
    assert english_ipa("cash") == "kˈæʃ"
    assert to_symbols("៙អាវនេះ nice ណាស់ ។៙") == ("ʔaʋneħ nˈaɪs ɳasˑ.", [])


def test_unknown_words_are_reported():
    assert to_symbols("មើល qzxv")[1] == ["qzxv"]


def test_ids_match_the_pretrained_table():
    assert max(TABLE.values()) == 177
    assert (TABLE["$"], TABLE["A"], TABLE["ᵻ"]) == (0, 17, 177)
    assert to_ids("aʔ.") == [TABLE["a"], TABLE["ʔ"], TABLE["."]]


def test_words_missing_from_the_dictionary():
    assert english_ipa("webcam") == english_ipa("web") + english_ipa("cam")
    assert english_ipa("vlog") == "vlˈɔːɡ"
    assert to_symbols("Covid litre pics prof remix")[1] == []
