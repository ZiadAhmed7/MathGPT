"""
tests.py

Simple tests for expression reconstruction.
Run from the project root with:
    python -m reconstruction.tests
or:
    python reconstruction/tests.py
"""

from __future__ import annotations
import json
import os
import unittest

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
try:
    from src.reconstruction.reconstruct import reconstruct_expression
except ImportError:
    from src.reconstruction.reconstruct import reconstruct_expression


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOCK_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "samples")


def load_json_file(filename: str):
    path = os.path.join(MOCK_DATA_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class TestExpressionReconstruction(unittest.TestCase):
    def test_sample1(self):
        data = load_json_file("sample1.json")
        result = reconstruct_expression(data)
        self.assertEqual(result["expression"], "2+3x^2")

    def test_sample2(self):
        data = load_json_file("sample2.json")
        result = reconstruct_expression(data)
        self.assertEqual(result["expression"], "(x+1)^2")

    def test_empty_input(self):
        result = reconstruct_expression([])
        self.assertEqual(result["expression"], "")

    def test_manual_case(self):
        data = [
            {"symbol": "x", "x": 10, "y": 40, "w": 18, "h": 28},
            {"symbol": "2", "x": 31, "y": 22, "w": 10, "h": 12},
        ]
        result = reconstruct_expression(data)
        self.assertEqual(result["expression"], "x^2")


if __name__ == "__main__":
    unittest.main()
