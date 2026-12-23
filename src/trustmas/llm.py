"""Thin Ollama client. One function = one worker call."""
import os
import requests

# OLLAMA_URL lets the Docker container reach Ollama running on the host.
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/generate"


def _generate(model: str, prompt: str, timeout: int = 300, temperature: float = 0.2) -> str:
    r = requests.post(OLLAMA, json={"model": model, "prompt": prompt,
                      "stream": False,
                      # num_predict caps reply length so a looping model can't hang the run
                      "options": {"temperature": temperature, "num_predict": 512}},
                      timeout=timeout)
    r.raise_for_status()
    return r.json()["response"]


def ask(model: str, question: str, timeout: int = 300) -> str:
    """Chain-of-thought answer in plain text."""
    prompt = ("Solve step by step. End with 'Final answer: <number>'.\n\n"
              f"Question: {question}")
    return _generate(model, prompt, timeout)


CODE_PROMPTS = {
    # v1: original prompt (results/verify_<model>.csv were made with this)
    "v1": ("Write a short Python program that solves this problem. The last "
           "line must be print(answer), printing only the final number. Use "
           "only plain Python and the math module. Reply with one ```python "
           "code block and nothing else.\n\n"
           "Question: {question}"),
    # v2: explicit rules + one worked example (small models copy the pattern)
    "v2": ("Write a Python program that solves the math word problem below.\n"
           "Rules:\n"
           "- Make one variable for each quantity in the problem, with a clear name.\n"
           "- Compute the answer step by step, one line per step, following the "
           "problem's wording exactly.\n"
           "- Do not round unless the problem asks for it.\n"
           "- The last line must be print(answer).\n"
           "Reply with one ```python code block and nothing else.\n\n"
           "Example:\n"
           "Question: A shop sells pens at $3 each. Sara buys 4 pens and pays "
           "with a $20 bill. How much change does she get?\n"
           "```python\n"
           "price_per_pen = 3\n"
           "pens_bought = 4\n"
           "paid = 20\n"
           "total_cost = price_per_pen * pens_bought\n"
           "answer = paid - total_cost\n"
           "print(answer)\n"
           "```\n\n"
           "Question: {question}"),
}


def ask_code(model: str, question: str, timeout: int = 300, prompt: str = "v1",
             temperature: float = 0.2) -> str:
    """A Python program that computes the answer (checked by the verifier)."""
    return _generate(model, CODE_PROMPTS[prompt].format(question=question), timeout,
                     temperature)


PLAN_PROMPT = ("Make a short plan for solving the math word problem below.\n"
               "Rules:\n"
               "- Write 2 to 5 numbered steps, one line each.\n"
               "- Each step says what to find and which numbers from the problem it uses.\n"
               "- Do not calculate anything and do not give the answer.\n"
               "Reply with the numbered steps and nothing else.\n\n"
               "Question: {question}")


def ask_plan(model: str, question: str, timeout: int = 300) -> str:
    """The planner's call: steps to follow, no calculation."""
    return _generate(model, PLAN_PROMPT.format(question=question), timeout).strip()


def with_plan(question: str, plan: str | None) -> str:
    """The question as the workers see it. Without a plan it is unchanged."""
    if not plan:
        return question
    return (f"{question}\n\nSuggested plan (follow it where it fits the question, "
            f"ignore any step that is wrong):\n{plan}")
