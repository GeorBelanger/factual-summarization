"""Tests for factsumm.utils."""

import pytest

from factsumm.utils import (
    clean_abstractive_summaries,
    clean_extractive_summaries,
    concatenate_dialog,
    get_references_from_summaries,
    get_tag_from_response_line,
    hash_dict,
)


# ---------------------------------------------------------------------------
# concatenate_dialog
# ---------------------------------------------------------------------------


def test_concatenate_dialog_basic():
    dialog = [
        {"sentences": ["Hello, how can I help?"]},
        {"sentences": ["My order hasn't arrived.", "It's been two weeks."]},
    ]
    result = concatenate_dialog(dialog)
    assert result == "Hello, how can I help?\nMy order hasn't arrived.\nIt's been two weeks."


def test_concatenate_dialog_single_turn():
    dialog = [{"sentences": ["Only one turn."]}]
    assert concatenate_dialog(dialog) == "Only one turn."


def test_concatenate_dialog_empty():
    assert concatenate_dialog([]) == ""


def test_concatenate_dialog_empty_sentences():
    dialog = [{"sentences": []}]
    assert concatenate_dialog(dialog) == ""


# ---------------------------------------------------------------------------
# hash_dict
# ---------------------------------------------------------------------------


def test_hash_dict_deterministic():
    config = {"lr": 2e-5, "steps": 1000, "model": "mixtral"}
    assert hash_dict(config) == hash_dict(config)


def test_hash_dict_different_configs():
    a = {"lr": 2e-5, "steps": 1000}
    b = {"lr": 1e-4, "steps": 1000}
    assert hash_dict(a) != hash_dict(b)


def test_hash_dict_key_order_independent():
    a = {"lr": 2e-5, "steps": 1000}
    b = {"steps": 1000, "lr": 2e-5}
    assert hash_dict(a) == hash_dict(b)


def test_hash_dict_returns_hex_string():
    result = hash_dict({"x": 1})
    assert isinstance(result, str)
    assert len(result) == 32  # MD5 hex digest length
    int(result, 16)  # must be valid hex


def test_hash_dict_nested():
    config = {"model": {"rank": 8, "alpha": 16}}
    result = hash_dict(config)
    assert isinstance(result, str)


def test_hash_dict_not_a_dict():
    with pytest.raises(ValueError, match="not a dict"):
        hash_dict([1, 2, 3])


def test_hash_dict_dot_in_key():
    with pytest.raises(ValueError, match="special purpose"):
        hash_dict({"model.name": "mixtral"})


def test_hash_dict_tuple_value():
    with pytest.raises(ValueError, match="tuples can't be hashed"):
        hash_dict({"dims": (8, 16)})


def test_hash_dict_list_of_dicts():
    config = {"layers": [{"size": 8}, {"size": 16}]}
    result = hash_dict(config)
    assert isinstance(result, str)


def test_hash_dict_list_of_non_dicts_raises():
    with pytest.raises(ValueError, match="all list elements must be dicts"):
        hash_dict({"layers": [{"size": 8}, "bad"]})


# ---------------------------------------------------------------------------
# clean_extractive_summaries
# ---------------------------------------------------------------------------


def test_clean_extractive_agent_prefix():
    assert clean_extractive_summaries("Agent: Hello there.") == "Hello there."


def test_clean_extractive_customer_prefix():
    assert clean_extractive_summaries("Customer: My order is late.") == "My order is late."


def test_clean_extractive_no_prefix():
    text = "This line has no speaker prefix."
    assert clean_extractive_summaries(text) == text


def test_clean_extractive_strips_whitespace():
    assert clean_extractive_summaries("Agent:   Spaced out.") == "Spaced out."


# ---------------------------------------------------------------------------
# clean_abstractive_summaries
# ---------------------------------------------------------------------------


def test_clean_abstractive_removes_citation_and_tag():
    line = "The customer reported a locked account. {1,2} {ISSUE}"
    assert clean_abstractive_summaries(line) == "The customer reported a locked account."


def test_clean_abstractive_no_citation():
    line = "Plain sentence without any citation."
    assert clean_abstractive_summaries(line) == line


def test_clean_abstractive_only_citation():
    line = "{1,2} {RESOLUTION}"
    assert clean_abstractive_summaries(line) == ""


def test_clean_abstractive_strips_trailing_space():
    line = "Agent resolved the issue. {3} {RESOLUTION}"
    result = clean_abstractive_summaries(line)
    assert not result.endswith(" ")


# ---------------------------------------------------------------------------
# get_tag_from_response_line
# ---------------------------------------------------------------------------


def test_get_tag_issue():
    line = "The customer reported a problem. {1,2} {ISSUE}"
    assert get_tag_from_response_line(line) == "ISSUE"


def test_get_tag_resolution():
    line = "The agent fixed the issue. {3} {RESOLUTION}"
    assert get_tag_from_response_line(line) == "RESOLUTION"


def test_get_tag_no_braces():
    assert get_tag_from_response_line("No tag here.") == ""


def test_get_tag_empty_braces():
    line = "Something {} happened."
    assert get_tag_from_response_line(line) == ""


def test_get_tag_feedback():
    line = "Customer was satisfied. {4} {FEEDBACK}"
    assert get_tag_from_response_line(line) == "FEEDBACK"


def test_get_tag_resolution_step():
    line = "Agent walked through steps. {5} {RESOLUTION STEP}"
    assert get_tag_from_response_line(line) == "RESOLUTION STEP"


# ---------------------------------------------------------------------------
# get_references_from_summaries
# ---------------------------------------------------------------------------


def test_get_references_single_group():
    line = "The issue was reported. {1,2} {ISSUE}"
    assert get_references_from_summaries(line) == [1, 2]


def test_get_references_single_number():
    line = "Agent resolved it. {3} {RESOLUTION}"
    assert get_references_from_summaries(line) == [3]


def test_get_references_multiple_groups():
    line = "Combined info. {1,2} {3,4} {ISSUE}"
    assert get_references_from_summaries(line) == [1, 2, 3, 4]


def test_get_references_no_citations():
    assert get_references_from_summaries("No references here.") == []


def test_get_references_tag_only_not_included():
    # {ISSUE} contains no digits, so should not be extracted
    line = "Something. {ISSUE}"
    assert get_references_from_summaries(line) == []
