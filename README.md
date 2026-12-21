# TrustMAS
Trust-aware multi-agent LLM framework (SRM final-year major project).
Planner + 3 workers + code verifier + trust scorer, evaluated on GSM8K.

## Setup (Windows, PowerShell)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull llama3.2:3b
ollama pull gemma2:2b
python scripts\baseline.py --model qwen2.5:3b --n 20
```
Your laptop (16 GB RAM, no NVIDIA GPU) runs 2-4B models on CPU: fine for development.
