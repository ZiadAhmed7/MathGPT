"""
reconstruct.py

Aggregates recognized symbols into a single, clean mathematical expression string.
Also detects and formats multi-digit mathematical exponents (superscripts).
"""

from __future__ import annotations
from typing import Any, Dict, List

try:
    from src.segmentation.order import order_symbols
    from src.reconstruction.superscript import is_superscript, is_exponent_continuation, normalize_symbol
except ImportError:
    from src.segmentation.order import order_symbols
    from src.reconstruction.superscript import is_superscript, is_exponent_continuation, normalize_symbol

Symbol = Dict[str, Any]


def reconstruct_expression(predictions: List[Symbol]) -> Dict[str, str]:
    """
    Transforms a list of recognized symbol dictionaries (with their bounding boxes)
    into a mathematically valid LaTeX/SymPy-compatible expression string.
    """
    if not predictions:
        return {"expression": ""}

    # Step 1: Ensure symbols are perfectly ordered from left to right
    ordered = order_symbols(predictions)
    expression_parts: List[str] = []

    i = 0
    while i < len(ordered):
        base = ordered[i]
        raw_symbol = base.get("symbol", "")

        # Step 2: Normalize model labels to standard math notation characters (e.g. 'multiply' -> '*')
        base_text = normalize_symbol(raw_symbol)

        if not base_text:
            i += 1
            continue

        expression_parts.append(base_text)

        # Step 3: Check if the subsequent symbol forms a superscript/exponent
        # If it is situated physically higher than the base and is smaller, we start a superscript block.
        j = i + 1
        if j < len(ordered) and is_superscript(base, ordered[j]):
            exponent_chars: List[str] = []
            prev_sup = None

            while j < len(ordered):
                curr = ordered[j]

                if prev_sup is None:
                    # The first character of the exponent must be a superscript of the base
                    if not is_superscript(base, curr):
                        break
                else:
                    # Subsequent characters must belong to the same exponent group
                    if not is_exponent_continuation(base, prev_sup, curr):
                        break

                exponent_chars.append(normalize_symbol(curr.get("symbol", "")))
                prev_sup = curr
                j += 1

            # If we found a valid exponent cluster, append the LaTeX power caret '^' and the exponent digits
            if exponent_chars:
                expression_parts.append("^")
                expression_parts.extend(exponent_chars)
                # Advance our main index past the exponent cluster
                i = j
                continue

        i += 1

    # Join components and strip spaces
    expression = "".join(expression_parts).replace(" ", "")
    return {"expression": expression}


if __name__ == "__main__":
    # Standard algebraic expression: 2 + 3x^2
    sample = [
        {"symbol": "2", "x": 10, "y": 40, "w": 18, "h": 28},
        {"symbol": "plus", "x": 35, "y": 44, "w": 14, "h": 14},
        {"symbol": "3", "x": 58, "y": 40, "w": 18, "h": 28},
        {"symbol": "letter_x", "x": 80, "y": 40, "w": 18, "h": 28},
        {"symbol": "2", "x": 102, "y": 24, "w": 10, "h": 12},  # Situates higher and smaller
    ]
    print("Reconstructed Sample Expression:", reconstruct_expression(sample))
