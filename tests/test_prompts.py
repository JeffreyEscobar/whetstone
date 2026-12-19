from whetstone.data import OUT_OF_SCOPE
from whetstone.prompts import INVALID, finetune_prompt, label_list_prompt, parse

LABELS = ["card_arrival", "top_up_limits", "disposable_card_limits", OUT_OF_SCOPE]


def test_parse_exact_and_messy():
    assert parse("card_arrival", LABELS) == "card_arrival"
    assert parse(" `card_arrival`.\n", LABELS) == "card_arrival"
    assert parse("Intent: card_arrival", LABELS) == "card_arrival"
    assert parse("Card Arrival", LABELS) == "card_arrival"


def test_parse_prefers_longest_label():
    assert parse("I think disposable_card_limits applies", LABELS) == "disposable_card_limits"


def test_parse_rejects_made_up_labels():
    assert parse("card_delivery_problem", LABELS) == INVALID
    assert parse("", LABELS) == INVALID


def test_label_list_prompt_lists_every_intent_and_the_escape_hatch():
    p = label_list_prompt(["a_b", "c_d"])
    assert "- a_b\n- c_d\n- out_of_scope" in p


def test_finetune_prompt_has_no_label_list():
    p = finetune_prompt("  where is my card ")
    assert p == "Customer message: where is my card\nIntent:"
