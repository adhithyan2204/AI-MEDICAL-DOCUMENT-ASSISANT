"""LLM backend: Ollama (local) or Anthropic API."""
import os
import requests

SYSTEM = (
    "You are an AI medical document explainer. Use only the supplied report context. "
    "Explain terms in simple language. Do not diagnose, prescribe, or recommend changing "
    "medication. If information is absent, say it is not present in the report. "
    "Encourage the user to discuss abnormal or concerning findings with a qualified doctor. "
    "This is educational information, not medical advice."
)

def generate(prompt, system=SYSTEM, provider=None):
    provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).lower()
    if provider == "ollama":
        url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
        model = os.getenv("OLLAMA_MODEL", "llama3.2")
        try:
            response = requests.post(
                url,
                json={"model": model, "stream": False,
                      "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": prompt}]},
                timeout=180,
            )
            response.raise_for_status()
            return response.json()["message"]["content"]
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError("Cannot connect to Ollama. Open Ollama and run: ollama pull llama3.2") from exc
        except requests.exceptions.Timeout as exc:
            raise RuntimeError("Ollama took too long to respond. Try again or use a smaller model.") from exc
        except (KeyError, ValueError) as exc:
            raise RuntimeError("Unexpected response from Ollama. Check that the model is installed.") from exc

    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Add your API key to the environment.")
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
            message = client.messages.create(
                model=model, max_tokens=1500, system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(block.text for block in message.content if hasattr(block, "text"))
        except ImportError as exc:
            raise RuntimeError("Install the Anthropic package: pip install anthropic") from exc
    raise ValueError("Unknown AI provider. Choose 'ollama' or 'anthropic'.")

def build_prompt(question, chunks, labs_text="", lang="English"):
    context = "\n\n".join(f"[Page {chunk['page']}]\n{chunk['text']}" for chunk in chunks)
    lab_section = f"\nDetected lab values (automated extraction; verify against the original report):\n{labs_text}\n" if labs_text else ""
    return (
        f"REPORT CONTEXT:\n{context}\n{lab_section}\n"
        f"USER QUESTION: {question}\n\n"
        f"Answer in {lang}. Mention relevant page numbers. Preserve test names, values, "
        "units, and reference ranges exactly as shown in the report."
    )
