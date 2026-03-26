"""
Utility functions for text processing, hashing, and prediction handling
in the factual summarization pipeline.
"""

import re
import hashlib
from typing import Any


def concatenate_dialog(dialog: list) -> str:
    """
    Join all sentences from a structured dialog into a newline-separated string.

    Parameters
    ----------
    dialog : list
        List of dialog turn dicts, each with a 'sentences' key.

    Returns
    -------
    str
        Newline-separated concatenation of all sentences across all turns.
    """
    all_sentences = []
    for item in dialog:
        all_sentences.extend(item["sentences"])
    return "\n".join(all_sentences)


def hash_dict(exp_dict: dict) -> str:
    """
    Create a deterministic MD5 hash for an experiment configuration dict.

    Useful for creating unique run identifiers from hyperparameter sets.
    Nested dicts are handled recursively. Lists of dicts are also supported.

    Parameters
    ----------
    exp_dict : dict
        An experiment configuration dictionary.

    Returns
    -------
    str
        A hex MD5 hash string uniquely identifying this configuration.
    """
    dict2hash = ""
    if not isinstance(exp_dict, dict):
        raise ValueError("exp_dict is not a dict")

    for k in sorted(exp_dict.keys()):
        if "." in k:
            raise ValueError(". has special purpose in key names")
        elif isinstance(exp_dict[k], dict):
            v = hash_dict(exp_dict[k])
        elif isinstance(exp_dict[k], tuple):
            raise ValueError(
                f"{exp_dict[k]} tuples can't be hashed yet, consider converting to lists"
            )
        elif (
            isinstance(exp_dict[k], list)
            and len(exp_dict[k])
            and isinstance(exp_dict[k][0], dict)
        ):
            v_str = ""
            for e in exp_dict[k]:
                if isinstance(e, dict):
                    v_str += hash_dict(e)
                else:
                    raise ValueError("all list elements must be dicts")
            v = v_str
        else:
            v = exp_dict[k]

        dict2hash += str(k) + "/" + str(v)

    hash_id = hashlib.md5(dict2hash.encode()).hexdigest()
    return hash_id


def clean_extractive_summaries(text: str) -> str:
    """
    Remove 'Agent:' or 'Customer:' speaker prefixes from an extractive summary line.

    Parameters
    ----------
    text : str
        A single extractive summary line, possibly prefixed with a speaker label.

    Returns
    -------
    str
        The cleaned text with speaker prefix removed.
    """
    if "Agent:" in text:
        text = text.split("Agent:")[1].strip()
    elif "Customer:" in text:
        text = text.split("Customer:")[1].strip()
    return text


def clean_abstractive_summaries(text: str) -> str:
    """
    Remove citation references and tags (everything from '{' onward) from an
    abstractive summary line.

    Parameters
    ----------
    text : str
        A single abstractive summary line, possibly with trailing '{ref} {tag}'.

    Returns
    -------
    str
        The cleaned summary text without reference or tag annotations.
    """
    text = text.split("{")[0].strip()
    return text


def get_tag_from_response_line(text: str) -> str:
    """
    Extract the semantic tag from a '{tag}' pattern in an abstractive summary line.

    Tags are labels such as ISSUE, RESOLUTION, FEEDBACK, QUESTION, etc.

    Parameters
    ----------
    text : str
        A line from the abstractive summary.

    Returns
    -------
    str
        The extracted tag string, or empty string if none found.
    """
    if "{" not in text or "}" not in text:
        return ""
    tag = text.split("{")[-1].split("}")[0].strip()
    return tag


def get_references_from_summaries(text: str) -> list:
    """
    Extract citation reference numbers from '{1,2,3}' style patterns in a summary line.

    Parameters
    ----------
    text : str
        A line from the abstractive summary with inline citations.

    Returns
    -------
    list of int
        All reference numbers found across all citation groups in the line.
    """
    matches = re.findall(r"\{([\d,]+)\}", text)
    list_of_line_numbers = []
    for match in matches:
        numbers = [int(num.strip()) for num in match.split(",")]
        list_of_line_numbers.extend(numbers)
    return list_of_line_numbers


def handle_extractive_predictions(df: Any) -> list:
    """
    Apply extractive summary cleaning to all rows in a DataFrame.

    Iterates over 'raw_predicted_extractive_summaries', cleans each line
    by removing speaker prefixes, and joins lines with spaces.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 'raw_predicted_extractive_summaries' column.

    Returns
    -------
    list of str
        Cleaned extractive summaries, one per dialogue.
    """
    cleaned_conversations = []
    for lines in df["raw_predicted_extractive_summaries"]:
        current_clean_conversation = []
        for line in lines.split("\n"):
            cleaned_line = clean_extractive_summaries(line)
            current_clean_conversation.append(cleaned_line)
        cleaned_conversations.append(" ".join(current_clean_conversation))
    return cleaned_conversations


def handle_abstractive_predictions(df: Any) -> list:
    """
    Apply abstractive summary cleaning to all rows in a DataFrame.

    Iterates over 'raw_predicted_abstractive_summaries', strips citation
    references and tags from each line, and joins lines with spaces.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 'raw_predicted_abstractive_summaries' column.

    Returns
    -------
    list of str
        Cleaned abstractive summaries, one per dialogue.
    """
    cleaned_conversations = []
    for lines in df["raw_predicted_abstractive_summaries"]:
        current_clean_conversation = []
        for line in lines.split("\n"):
            cleaned_line = clean_abstractive_summaries(line)
            current_clean_conversation.append(cleaned_line)
        cleaned_conversations.append(" ".join(current_clean_conversation))
    return cleaned_conversations


def handle_reference_predictions(df: Any) -> list:
    """
    Extract citation reference numbers from all abstractive predictions in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 'raw_predicted_abstractive_summaries' column.

    Returns
    -------
    list of list of int
        For each dialogue, a flat list of all extracted reference numbers.
    """
    list_of_list_of_references = []
    for lines in df["raw_predicted_abstractive_summaries"]:
        current_list_of_references = []
        for line in lines.split("\n"):
            list_of_references = get_references_from_summaries(line)
            current_list_of_references.extend(list_of_references)
        list_of_list_of_references.append(current_list_of_references)
    return list_of_list_of_references


def handle_tag_predictions(df: Any) -> list:
    """
    Extract semantic tags from all abstractive predictions in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a 'raw_predicted_abstractive_summaries' column.

    Returns
    -------
    list of set of str
        For each dialogue, a set of all unique tags found across summary lines.
    """
    tags_per_conv = []
    for lines in df["raw_predicted_abstractive_summaries"]:
        current_tags = []
        for line in lines.split("\n"):
            tag = get_tag_from_response_line(line)
            if len(tag) == 0:
                continue
            current_tags.append(tag)
        tags_per_conv.append(set(current_tags))
    return tags_per_conv
