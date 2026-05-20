"""
steps.py

Uses SymPy (Symbolic Python library) to systematically isolate variables 
and generate step-by-step mathematical algebraic solutions.
"""

from sympy import symbols, simplify, latex
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application
)

# Deprecated: x = symbols("x")
# We now dynamically detect the variable from the parsed expression.

# Transform configuration allowing parsing of implicit multiplication (e.g. '3x' -> '3*x')
TRANSFORMS = (
    standard_transformations +
    (implicit_multiplication_application,)
)


def parse_side(text: str):
    """
    Parses a single side string of an equation into a SymPy Symbolic expression.
    """
    text = text.replace("^", "**")  # Map LaTeX exponent caret to standard Python operator
    text = text.replace(" ", "")

    return parse_expr(
        text,
        transformations=TRANSFORMS
    )


def fmt(expr):
    """
    Converts a SymPy expression to a clean display string without explicit multiplication asterisks.
    """
    return latex(expr, mul_symbol="")


def generate_steps(equation: str):
    """
    Systematically solves standard equations (e.g. Ax + B = Cx + D) by isolating the target variable,
    compiling structured Latex representations for each step.
    """
    # Standard algebraic solver expects exactly one equal sign
    left_text, right_text = equation.split("=")

    lhs = parse_side(left_text)
    rhs = parse_side(right_text)

    # Dynamically find the variable to solve for
    free_vars = lhs.free_symbols.union(rhs.free_symbols)
    if not free_vars:
        return [] # No variables, pure arithmetic
        
    target_var = None
    for v in free_vars:
        if v.name == "x":
            target_var = v
            break
    if target_var is None:
        target_var = list(free_vars)[0]

    steps = []
    step_no = 1

    # --- STEP 1: ISOLATE VARIABLE TERMS ON LEFT HAND SIDE ---
    # Move variable terms from right side to left side.
    rhs_coeff = simplify(rhs.expand().coeff(target_var))

    if rhs_coeff != 0:
        term = rhs_coeff * target_var

        lhs = simplify(lhs - term)
        rhs = simplify(rhs - term)

        steps.append({
            "step": step_no,
            "latex": f"{fmt(lhs)} = {fmt(rhs)}",
            "rule": "subtract"
        })

        step_no += 1

    # Move numbers without variables from the left side to the right side.
    lhs_const = simplify(lhs.expand().subs(target_var, 0))

    if lhs_const != 0:
        lhs = simplify(lhs - lhs_const)
        rhs_display = f"{fmt(rhs)} - {fmt(lhs_const)}"

        # Record visual transfer step
        steps.append({
            "step": step_no,
            "latex": f"{fmt(lhs)} = {rhs_display}",
            "rule": "subtract"
        })
        step_no += 1

        # Record simplification calculation step
        rhs = simplify(rhs - lhs_const)
        steps.append({
            "step": step_no,
            "latex": f"{fmt(lhs)} = {fmt(rhs)}",
            "rule": "simplify"
        })
        step_no += 1

    # --- STEP 3: ISOLATE TARGET VARIABLE BY COEFFICIENT DIVISION ---
    # Divide both sides by the variable's coefficient to obtain final single variable value.
    coeff = simplify(lhs.expand().coeff(target_var))

    if coeff != 1:
        lhs = simplify(lhs / coeff)
        rhs = simplify(rhs / coeff)

        steps.append({
            "step": step_no,
            "latex": f"{fmt(lhs)} = {fmt(rhs)}",
            "rule": "divide"
        })

    return steps
