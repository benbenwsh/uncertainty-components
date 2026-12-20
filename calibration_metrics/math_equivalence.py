"""Hendrycks MATH answer equivalence.

This is the string normalizer from Hendrycks et al. (``modeling/math_equivalence.py``
in the MATH repository): strip LaTeX formatting, then compare the strings.
It does not call a computer-algebra system. ``sympy`` is already installed in
the environment and is not required here.
"""

from __future__ import annotations


def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if not substr:
                return string
            if substr[0] == "{":
                new_str += substr
                continue
            if len(substr) < 2:
                return string
            a = substr[0]
            b = substr[1]
            if b != "{":
                post_substr = substr[2:]
                new_str += "{" + a + "}{" + b + "}" + post_substr
            else:
                post_substr = substr[2:]
                new_str += "{" + a + "}" + b + post_substr
    return new_str


def _fix_a_slash_b(string: str) -> str:
    if len(string.split("/")) != 2:
        return string
    a_str, b_str = string.split("/")
    try:
        a_int = int(a_str)
        b_int = int(b_str)
        if string != f"{a_int}/{b_int}":
            return string
        return "\\frac{" + str(a_int) + "}{" + str(b_int) + "}"
    except ValueError:
        return string


def _remove_right_units(string: str) -> str:
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        if len(splits) == 2:
            return splits[0]
    return string


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split and split[0] != "{":
            new_string += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def strip_string(string: str) -> str:
    string = str(string).replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)
    return string


def is_equiv(str1: str | None, str2: str | None) -> bool:
    """Return True when two answers match after Hendrycks normalization."""
    if str1 is None and str2 is None:
        return True
    if str1 is None or str2 is None:
        return False
    try:
        return strip_string(str1) == strip_string(str2)
    except Exception:
        return str(str1) == str(str2)


def hendrycks_correct(prediction: str | None, gold_answers: list[str]) -> float:
    """1.0 when ``prediction`` is equivalent to any gold alias, else 0.0."""
    if prediction is None:
        return 0.0
    for gold in gold_answers:
        if is_equiv(prediction, gold):
            return 1.0
    return 0.0
