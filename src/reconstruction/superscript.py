"""
superscript.py

Spatial math reconstruction helpers that detect exponents (superscripts)
and normalize raw neural network class labels into formal math operators.
"""

from __future__ import annotations
from typing import Any, Dict

Symbol = Dict[str, Any]

# Mapping table to standardize raw model outputs into formal operators
COMMON_NORMALIZATION_MAP = {
    "×": "*",
    "multiply": "*",
    "÷": "/",
    "divide": "/",
    "−": "-",
    "minus": "-",
    "–": "-",
    "—": "-",
    "plus": "+",
    "equals": "=",
    "lparen": "(",
    "rparen": ")",
    "letter_a": "a",
    "letter_b": "b",
    "letter_n": "n",
    "letter_x": "x",
    "letter_y": "y",
    "letter_z": "z",
    " ": "",
}


def _center_y(sym: Symbol) -> float:
    """
    Finds the vertical center coordinate of a bounding box.
    """
    return float(sym.get("y", 0)) + float(sym.get("h", 0)) / 2.0


def normalize_symbol(raw_symbol: Any) -> str:
    """
    Standardizes neural network output strings to formal math characters.
    """
    if raw_symbol is None:
        return ""

    s = str(raw_symbol).strip()

    if s in COMMON_NORMALIZATION_MAP:
        return COMMON_NORMALIZATION_MAP[s]

    return s


def is_superscript(base: Symbol, curr: Symbol) -> bool:
    """
    Geometrically verifies if a symbol is a superscript (exponent) of a base symbol.
    
    Heuristics:
    1. Vertical Height (above): The exponent's y-center must sit higher than the base.
    2. Size (smaller): Exponent height must be significantly smaller (<= 85% of base).
    3. Position (to the right): Exponent must sit horizontally to the right of the base.
    """
    base_y = _center_y(base)
    curr_y = _center_y(curr)

    base_h = float(base.get("h", 0))
    base_x = float(base.get("x", 0))
    base_w = float(base.get("w", 0))
    curr_h = float(curr.get("h", 0))
    curr_x = float(curr.get("x", 0))

    # Higher center of gravity
    above = curr_y < base_y - max(4.0, base_h * 0.20)
    # Physically smaller bounds
    smaller = curr_h <= base_h * 0.85 if base_h > 0 else False
    # Situated to the right of the base symbol's left bounds
    to_right = curr_x >= base_x + base_w * 0.15

    return above and smaller and to_right


def is_exponent_continuation(base: Symbol, prev_sup: Symbol, curr: Symbol) -> bool:
    """
    Checks if a character continues a multi-digit exponent (e.g. '0' in 'x^10').
    Ensures they reside in the same vertical alignment and are closely packed horizontally.
    """
    if not is_superscript(base, curr):
        return False

    base_h = float(base.get("h", 0))
    base_w = float(base.get("w", 0))

    prev_mid = _center_y(prev_sup)
    curr_mid = _center_y(curr)

    # 1. Vertical band check: must share roughly the same horizontal center line
    same_vertical_band = abs(curr_mid - prev_mid) <= max(6.0, base_h * 0.25)

    # 2. Horizontal proximity check: must sit closely adjacent horizontally
    prev_right_edge = float(prev_sup.get("x", 0)) + float(prev_sup.get("w", 0))
    close_horizontally = (float(curr.get("x", 0)) - prev_right_edge) <= max(15.0, base_w * 0.8)

    return same_vertical_band and close_horizontally
