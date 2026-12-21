"""Thin Ollama client. One function = one worker call."""
import requests

OLLAMA = "http://localhost:11434/api/generate"

def ask(model: str, question: str, timeout: int = 300) -> str:
    prompt = ("Solve step by step. End with 'Final answer: <number>'.\n\n"
              f"Question: {question}")
    r = requests.post(OLLAMA, json={"model": model, "prompt": prompt,
                      "stream": False,
                      # num_predict caps reply length so a looping model can't hang the run
                      "options": {"temperature": 0.2, "num_predict": 512}}, timeout=timeout)
    r.raise_for_status()
    return r.json()["response"]
