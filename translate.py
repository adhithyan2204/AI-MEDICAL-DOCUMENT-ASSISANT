"""Supported answer languages and LLM-based translation."""
from llm import generate

LANGUAGES = {
    "English": "en", "தமிழ் (Tamil)": "ta", "हिन्दी (Hindi)": "hi",
    "తెలుగు (Telugu)": "te", "മലയാളം (Malayalam)": "ml",
    "ಕನ್ನಡ (Kannada)": "kn", "বাংলা (Bengali)": "bn",
    "मराठी (Marathi)": "mr", "Español": "es", "Français": "fr",
    "Deutsch": "de", "العربية (Arabic)": "ar",
}

def translate_text(text, lang_name, provider=None):
    prompt = (
        f"Translate the following text into {lang_name}. Preserve all medical names, "
        f"numbers, units, and reference ranges. Return only the translation:\n\n{text}"
    )
    return generate(prompt, system="You are a careful translator. Do not add or remove facts.",
                    provider=provider)
