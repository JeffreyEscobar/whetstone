from collections import Counter

from whetstone.data import Example, _clean_label, sample


def test_clean_label_fixes_the_two_odd_raw_labels():
    assert _clean_label("Refund_not_showing_up") == "refund_not_showing_up"
    assert _clean_label("reverted_card_payment?") == "reverted_card_payment"


def test_sample_is_stratified_and_deterministic():
    rows = [Example(f"{lab}{i}", lab, "known") for lab in "abcd" for i in range(10)]
    s1, s2 = sample(rows, 8), sample(rows, 8)
    assert s1 == s2
    assert Counter(e.label for e in s1) == {"a": 2, "b": 2, "c": 2, "d": 2}
    assert sample(rows, 100) == rows
