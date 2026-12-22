"""Thin Ollama client. One function = one worker call."""
import os
import requests

# OLLAMA_URL lets the Docker container reach Ollama running on the host.
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/generate"


def _generate(model: str, prompt: str, timeout: int = 300) -> str:
    r = requests.post(OLLAMA, json={"model": model, "prompt": prompt,
                      "stream": False,
                      # num_predict caps reply length so a looping model can't hang the run
                      "options": {"temperature": 0.2, "num_predict": 512}}, timeout=timeout)
    r.raise_for_status()
    return r.json()["response"]


def ask(model: str, question: str, timeout: int = 300) -> str:
    """Chain-of-thought answer in plain text."""
    prompt = ("Solve step by step. End with 'Final answer: <number>'.\n\n"
              f"Question: {question}")
    return _generate(model, prompt, timeout)


def ask_code(model: str, question: str, timeout: int = 300) -> str:
    """A Python program that computes the answer (checked by the verifier)."""
    prompt = ("Write a short Python program that solves this problem. The last "
              "line must be print(answer), printing only the final number. Use "
              "only plain Python and the math module. Reply with one ```python "
              "code block and nothing else.\n\n"
              f"Question: {question}")
    return _generate(model, prompt, timeout)
