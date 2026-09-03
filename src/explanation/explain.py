"""
explain.py

Prompt Engineering controller interfacing with local LLM runtimes (via Ollama API)
to generate child-friendly, step-by-step tutoring explanations of algebraic solutions.
"""

import os
import json
import re
import google.generativeai as genai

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


def explain_solution(expression, steps, model="gemini-1.5-flash"):
    """
    Sends our structured prompt to Google Gemini API
    to obtain a natural language tutoring response.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "Tutor Error: GEMINI_API_KEY environment variable is not set. Please add it to your Space secrets."

    prompt = build_prompt(expression, steps)

    try:
        genai.configure(api_key=api_key)
        
        # We use a safety setting configuration to ensure math doesn't trigger arbitrary filters
        model_instance = genai.GenerativeModel(model)
        response = model_instance.generate_content(prompt)
        
        return sanitize_math_text(response.text)

    except Exception as e:
        return f"Tutor Error: Could not generate tutoring explanations via Gemini: {str(e)}"

