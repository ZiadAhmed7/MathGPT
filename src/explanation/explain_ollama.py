"""
explain_old_ollama.py

Original Prompt Engineering controller interfacing with local LLM runtimes (via Ollama API)
to generate child-friendly, step-by-step tutoring explanations of algebraic solutions.
"""

import requests
import json
import re

def sanitize_math_text(text: str) -> str:
    """Removes or converts LaTeX syntax into plain readable text."""
    # Remove math mode delimiters
    text = text.replace('\\(', '').replace('\\)', '')
    text = text.replace('\\[', '').replace('\\]', '')
    
    # Convert basic \frac{A}{B} to A / B
    text = re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}', r'\1 / \2', text)
    
    # Replace common math symbols
    text = text.replace('\\cdot', '*').replace('\\times', '*').replace('\\div', '/')
    text = text.replace('\\left', '').replace('\\right', '')
    
    # Remove any remaining standalone backslashes except newlines
    text = re.sub(r'\\(?![n])', '', text)
    
    return text.strip()


def build_prompt(expression, steps):
    """
    Constructs a highly structured tutoring instructions prompt containing the 
    expression and solved steps, enforcing strict persona rules.
    """
    # Format parsed steps as a readable bulleted lists
    formatted_steps = "\n".join(
        [f"Step {s['step']}: {s['latex']} ({s['rule']})" for s in steps]
    )

    prompt = f"""
You are a concise math solver.
Do NOT write paragraphs, theories, or conceptual explanations.
Do NOT use LaTeX (like \\frac or ^). Use plain text (like / and ^).

Target Equation:
{expression}

Solved Algebraic Steps:
{formatted_steps}

Format your output EXACTLY like this example:

1. Divide both sides by 7

   x = 2
"""
    return prompt


def explain_solution(expression, steps, model="phi3-short"):
    """
    Sends our structured prompt to a locally hosted Ollama instance 
    to obtain a natural language tutoring response.
    """
    prompt = build_prompt(expression, steps)

    try:
        # Standard HTTP post request to local Ollama runtime port
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False  # Block and return complete response in a single JSON payload
            },
            timeout=60
        )

        response.raise_for_status()
        raw_text = response.json()["response"]
        return sanitize_math_text(raw_text)

    except requests.exceptions.ConnectionError:
        # Graceful fallback warning if the local LLM container is not active
        return "Ollama is not active. Start it using 'ollama run phi3-short' to enable explanations."

    except Exception as e:
        return f"Tutor Error: Could not generate tutoring explanations: {str(e)}"
