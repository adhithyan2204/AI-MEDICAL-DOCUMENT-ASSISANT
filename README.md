AI Medical Document Assistant (RAG + LLM)

PDF -> text (OCR fallback) -> line-aware chunks -> embeddings -> FAISS -> retrieval -> LLM answer with page citations. Lab values are flagged High/Low by regex before reaching the LLM.

Setup
pip install -r requirements.txt
# OCR for scanned PDFs also needs the Tesseract binary installed
Run with Claude API
export ANTHROPIC_API_KEY=your_key
streamlit run app.py
Run fully local (private)
ollama pull llama3
export LLM_PROVIDER=ollama
streamlit run app.py
Translation and voice
Pick an answer language in the sidebar (Tamil, Hindi, Telugu, Malayalam, Kannada, Bengali, Marathi, English, Spanish, French, German, Arabic). Questions can be asked in any language (multilingual embeddings).
Each answer has a "Translate" button to convert it into the currently selected language.
Voice input: record with the mic widget; local Whisper (faster-whisper) transcribes and auto-detects the language.
Voice output: "Listen" button per answer, or turn on "Read answers aloud". Uses gTTS, which needs internet. First run downloads the Whisper model.
Files
app.py Streamlit UI (upload, summarize, explain labs, chat, sources)
rag.py Extraction, OCR, chunking, embeddings, FAISS store
labs.py Lab value parser and abnormal flagging
llm.py Claude / Ollama backend and prompt
translate.py Language list and translation
voice.py Speech-to-text (Whisper) and text-to-speech (gTTS)
