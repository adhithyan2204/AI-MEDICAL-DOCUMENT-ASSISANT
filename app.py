"""Automatic AI Medical Report Analyzer (Streamlit + PyMuPDF + Ollama + gTTS).
Upload a PDF -> automatic analysis -> voice + PDF download.   Run: python -m streamlit run app.py
"""
import hashlib, html, io, json, os, re
import fitz  # PyMuPDF
import requests
import streamlit as st

# ----------------------------------------------------------------- texts
T = {
    "en": dict(
        code="en", name="English", title="Automatic Medical Report Analyzer",
        upload="Upload your medical report (PDF)", wait="Reading and analyzing your report...",
        summary="Overall Report Summary", normal="Normal Results", abnormal="Abnormal Results",
        concerns="Possible Health Concerns", recs="Recommendations",
        test="Test", value="Measured value", rng="Reference range", status="Status",
        total="Total tests", n_ok="Normal", n_bad="Abnormal",
        HIGH="HIGH", LOW="LOW", NORMAL="NORMAL",
        none_bad="No abnormal values were found.", none_c="No concerns identified.",
        listen="🔊 Listen to analysis", pdf="⬇️ Download analysis as PDF",
        disc="This is not medical advice or a diagnosis. Please consult a doctor.",
        static_recs=["Discuss all abnormal results with your doctor.",
                     "Do not start or stop any medicine based on this analysis.",
                     "Seek urgent medical care if you feel very unwell, whatever the results."]),
    "ta": dict(
        code="ta", name="Tamil (தமிழ்)", title="தானியங்கி மருத்துவ அறிக்கை பகுப்பாய்வி",
        upload="உங்கள் மருத்துவ அறிக்கையை (PDF) பதிவேற்றவும்", wait="அறிக்கை படித்து பகுப்பாய்வு செய்யப்படுகிறது...",
        summary="அறிக்கையின் மொத்த சுருக்கம்", normal="சாதாரண முடிவுகள்", abnormal="அசாதாரண முடிவுகள்",
        concerns="சாத்தியமான உடல்நலக் கவலைகள்", recs="பரிந்துரைகள்",
        test="பரிசோதனை", value="அளவிடப்பட்ட மதிப்பு", rng="குறிப்பு வரம்பு", status="நிலை",
        total="மொத்த பரிசோதனைகள்", n_ok="சாதாரணம்", n_bad="அசாதாரணம்",
        HIGH="அதிகம்", LOW="குறைவு", NORMAL="சாதாரணம்",
        none_bad="அசாதாரண மதிப்புகள் எதுவும் இல்லை.", none_c="கவலைக்குரிய எதுவும் கண்டறியப்படவில்லை.",
        listen="🔊 பகுப்பாய்வைக் கேளுங்கள்", pdf="⬇️ பகுப்பாய்வை PDF ஆகப் பதிவிறக்கவும்",
        disc="இது மருத்துவ ஆலோசனையோ நோய் கண்டறிதலோ அல்ல. தயவுசெய்து மருத்துவரை அணுகவும்.",
        static_recs=["அசாதாரண முடிவுகளை உங்கள் மருத்துவருடன் கலந்தாலோசிக்கவும்.",
                     "இந்த பகுப்பாய்வின் அடிப்படையில் எந்த மருந்தையும் தொடங்கவோ நிறுத்தவோ வேண்டாம்.",
                     "முடிவுகள் எவ்வாறு இருந்தாலும், மிகவும் உடல்நலம் குன்றியதாக உணர்ந்தால் உடனடியாக மருத்துவ உதவியை நாடுங்கள்."]),
}

# ----------------------------------------------------------------- PDF reading
OCR_ERRORS = []
_RAPID = None


def rows_from_boxes(res, tol=18):
    """RapidOCR gives text boxes; group them into table rows (same y) ordered left to right."""
    items = sorted((sum(p[1] for p in b) / 4, b[0][0], t) for b, t, *_ in res)
    rows, cur, cy = [], [], None
    for y, x, t in items:
        if cy is not None and abs(y - cy) > tol:
            rows.append(cur); cur = []
        cur.append((x, t)); cy = y
    if cur: rows.append(cur)
    return "\n".join(" ".join(t for _, t in sorted(r)) for r in rows)


def ocr_page(page):
    """Try Tesseract first, then RapidOCR (pip-only, no extra program to install)."""
    global _RAPID
    from PIL import Image
    pix = page.get_pixmap(dpi=250)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    try:
        import pytesseract
        for p in (os.getenv("TESSERACT_PATH", ""), "C:/Program Files/Tesseract-OCR/tesseract.exe",
                  "C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"):
            if p and os.path.exists(p):
                pytesseract.pytesseract.tesseract_cmd = p
                break
        return pytesseract.image_to_string(img, config="--psm 6")
    except Exception as ex:
        OCR_ERRORS.append("Tesseract: " + str(ex))
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR
        _RAPID = _RAPID or RapidOCR()
        res, _ = _RAPID(np.array(img))
        return rows_from_boxes(res or [])
    except Exception as ex:
        OCR_ERRORS.append("RapidOCR: " + str(ex))
    return ""


def extract_text(pdf_bytes):
    """Rebuild table rows from word positions so 'Hemoglobin 10.2 g/dL 12-16' stays on one line."""
    doc, out = fitz.open(stream=pdf_bytes, filetype="pdf"), []
    for page in doc:
        words = sorted(page.get_text("words"), key=lambda w: (w[1] + w[3]) / 2)
        if len(words) < 5:  # scanned page -> OCR
            out.append(ocr_page(page))
            continue
        rows, cur, cy = [], [], None
        for w in words:
            y = (w[1] + w[3]) / 2
            if cy is not None and abs(y - cy) > 4:
                rows.append(cur); cur = []
            cur.append(w); cy = y
        rows.append(cur)
        out += [" ".join(w[4] for w in sorted(r, key=lambda w: w[0])) for r in rows]
    return "\n".join(out)


UNIT = r"(?:10\^\d+/?[A-Za-zµμ]+|[A-Za-zµμ%/\.\^][A-Za-zµμ%/\.\^0-9]*)"
LAB = re.compile(
    r"^(?P<name>[A-Za-z][A-Za-z0-9 \-\(\)/%,\.]*?)[ \t]*:?[ \t]+(?P<val>\d+(?:\.\d+)?)[ \t]*[HL]?[ \t]*"
    r"(?P<unit>" + UNIT + r")?[ \t]*\(?(?P<lo>\d+(?:\.\d+)?)[ \t]*(?:-|–|to)[ \t]*(?P<hi>\d+(?:\.\d+)?)\)?"
    r"[ \t]*(?P<unit2>" + UNIT + r")?", re.MULTILINE | re.IGNORECASE)


def make_lab(name, val, unit, lo, hi):
    val, lo, hi = float(val), float(lo), float(hi)
    if lo >= hi or not (2 <= len(str(name).strip()) <= 45):
        return None
    st_ = "LOW" if val < lo else "HIGH" if val > hi else "NORMAL"
    return dict(test=str(name).strip(" :-"), value=val, unit=unit or "", low=lo, high=hi, status=st_)


def parse_labs(text):
    labs, seen = [], set()
    for m in LAB.finditer(text):
        l = make_lab(m["name"], m["val"], m["unit"] or m["unit2"], m["lo"], m["hi"])
        if l and l["test"].lower() not in seen:
            seen.add(l["test"].lower()); labs.append(l)
    return labs


# ----------------------------------------------------------------- Ollama
def ollama(prompt, system, model, json_mode=True):
    body = {"model": model, "stream": False, "options": {"temperature": 0.2, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    if json_mode:
        body["format"] = "json"
    r = requests.post(os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat"), json=body, timeout=900)
    r.raise_for_status()
    return r.json()["message"]["content"]


def to_json(s):
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        try:
            return json.loads(m.group(0)) if m else {}
        except Exception:
            return {}


def extract_labs_llm(text, model):
    """Fallback when the regex finds nothing: let the LLM read the table, Python decides High/Low."""
    d = to_json(ollama(
        'Extract every lab test that has a numeric value AND a numeric reference range. Return JSON: '
        '{"tests":[{"test":"","value":0,"unit":"","low":0,"high":0}]}\n\nREPORT:\n' + text[:9000],
        "You extract data from medical reports. Output JSON only.", model))
    labs = []
    for t in d.get("tests", []):
        try:
            l = make_lab(t["test"], t["value"], t.get("unit"), t["low"], t["high"])
            if l: labs.append(l)
        except Exception:
            pass
    return labs


def analyze(text, labs, lang, model):
    bad = [l for l in labs if l["status"] != "NORMAL"]
    bad_txt = "\n".join(f"- {l['test']}: {l['value']} {l['unit']} (ref {l['low']}-{l['high']}) = {l['status']}" for l in bad) or "None"
    prompt = (
        f"Report excerpt:\n{text[:8000]}\n\nAbnormal values (already checked, trust these):\n{bad_txt}\n"
        f"Normal tests: {len(labs) - len(bad)}\n\nWrite for a patient in simple {lang['name']}. Return JSON with keys:\n"
        '"summary": 3-5 simple sentences about the whole report,\n'
        '"concerns": list of {"test": name, "meaning": what this abnormal value may indicate and whether it needs medical attention} '
        "(one per abnormal value; empty list if none),\n"
        '"recommendations": list of 2-4 short extra suggestions (lifestyle or follow-up tests to ask the doctor about).\n'
        "Rules: never diagnose, never name medicines or doses. Keep test names, numbers and units in English letters."
        + (" Write all text values in Tamil script (தமிழ்)." if lang["code"] == "ta" else ""))
    d = to_json(ollama(prompt, "You are a careful medical report explainer. Output JSON only.", model))
    return dict(summary=str(d.get("summary", "")).strip() or "—",
                concerns=[c for c in d.get("concerns", []) if isinstance(c, dict)],
                recs=[str(r) for r in d.get("recommendations", [])])


# ----------------------------------------------------------------- output builders
def speech_text(L, labs, a):
    parts = [L["summary"] + ".", a["summary"], L["abnormal"] + "."]
    bad = [l for l in labs if l["status"] != "NORMAL"]
    parts += [f"{l['test']}: {l['value']:g} {l['unit']}, {L[l['status']]}. {L['rng']}: {l['low']:g} - {l['high']:g}." for l in bad] or [L["none_bad"]]
    parts += [L["concerns"] + "."] + [f"{c.get('test', '')}: {c.get('meaning', '')}" for c in a["concerns"]]
    parts += [L["recs"] + "."] + L["static_recs"] + a["recs"] + [L["disc"]]
    return "\n".join(parts)


def speak(text, code):
    from gtts import gTTS  # needs internet
    buf = io.BytesIO()
    gTTS(re.sub(r"[*_#`>|]+", " ", text), lang=code).write_to_fp(buf)
    return buf.getvalue()


def tamil_font():
    for p in [os.path.join(os.path.dirname(os.path.abspath(__file__)), "NotoSansTamil-Regular.ttf"),
              "C:/Windows/Fonts/Nirmala.ttf", "C:/Windows/Fonts/nirmala.ttf",
              "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf"]:
        if os.path.exists(p):
            return p
    return None


def make_pdf(L, labs, a):
    e, row = html.escape, lambda l, c="": (
        f"<tr style='{c}'><td>{e(l['test'])}</td><td>{l['value']:g} {e(l['unit'])}</td>"
        f"<td>{l['low']:g} - {l['high']:g}</td><td>{L[l['status']]}</td></tr>")
    head = f"<tr><th>{L['test']}</th><th>{L['value']}</th><th>{L['rng']}</th><th>{L['status']}</th></tr>"
    ok = "".join(row(l) for l in labs if l["status"] == "NORMAL")
    bad = "".join(row(l, "background-color:#ffd6d6;color:#b00020;") for l in labs if l["status"] != "NORMAL")
    body = (f"<h1>{L['title']}</h1><h2>{L['summary']}</h2><p>{e(a['summary'])}</p>"
            f"<h2>{L['normal']}</h2><table>{head}{ok}</table>"
            f"<h2>{L['abnormal']}</h2>" + (f"<table>{head}{bad}</table>" if bad else f"<p>{L['none_bad']}</p>") +
            f"<h2>{L['concerns']}</h2>" + ("".join(f"<p><b>{e(str(c.get('test','')))}</b>: {e(str(c.get('meaning','')))}</p>" for c in a["concerns"]) or f"<p>{L['none_c']}</p>") +
            f"<h2>{L['recs']}</h2><ul>" + "".join(f"<li>{e(r)}</li>" for r in L["static_recs"] + a["recs"]) +
            f"</ul><p><i>{L['disc']}</i></p>")
    font, css, arch = tamil_font(), "", None
    fam = "sans-serif"
    if font:
        css = f"@font-face{{font-family:'UIFont';src:url('{os.path.basename(font)}');}}"
        arch, fam = fitz.Archive(os.path.dirname(font)), "'UIFont'"
    css += (f"body{{font-family:{fam};font-size:10.5pt}} h1{{color:#1f4e79}} h2{{color:#1f4e79;margin-top:14pt}} "
            "table{border-collapse:collapse;width:100%} td,th{border:1px solid #999;padding:3pt;text-align:left}")
    buf = io.BytesIO(); writer = fitz.DocumentWriter(buf)
    story, media = fitz.Story(html=body, user_css=css, archive=arch), fitz.paper_rect("a4")
    more = 1
    while more:
        dev = writer.begin_page(media)
        more, _ = story.place(media + (36, 36, -36, -36))
        story.draw(dev); writer.end_page()
    writer.close()
    return buf.getvalue()


# ----------------------------------------------------------------- UI
st.set_page_config(page_title="Medical Report Analyzer", page_icon="🩺", layout="wide")
lang_choice = st.sidebar.radio("Language / மொழி", ["English", "தமிழ் (Tamil)"])
L = T["ta" if "Tamil" in lang_choice else "en"]
model = st.sidebar.text_input("Ollama model", "llama3")
st.title("🩺 " + L["title"])
st.caption(L["disc"])

up = st.file_uploader(L["upload"], type="pdf")
if not up:
    st.stop()

data = up.getvalue()
fid = hashlib.md5(data).hexdigest()
ss = st.session_state
try:
    if ss.get("fid") != fid:
        with st.spinner(L["wait"]):
            text = extract_text(data)
            if len(text.strip()) < 20:
                st.error("This PDF is a scan (image) and OCR could not read it.")
                st.info("Run:  pip install rapidocr-onnxruntime   then restart the app. "
                        "Or upload a text-based PDF (one where you can select/copy the text).")
                if OCR_ERRORS: st.caption(f"OCR error: {OCR_ERRORS[-1][:300]}")
                st.stop()
            labs = parse_labs(text) or extract_labs_llm(text, model)
        ss.update(fid=fid, text=text, labs=labs, analyses={}, audio={})
    labs, key = ss.labs, L["code"]
    if key not in ss.analyses:
        with st.spinner(L["wait"]):
            ss.analyses[key] = analyze(ss.text, labs, L, model)
except requests.exceptions.ConnectionError:
    st.error("Cannot reach Ollama. Install it from ollama.com, run 'ollama pull llama3', keep it running, then refresh.")
    st.stop()
except Exception as ex:
    st.error(f"Analysis failed: {ex}"); st.stop()

a = ss.analyses[key]
ok = [l for l in labs if l["status"] == "NORMAL"]
bad = [l for l in labs if l["status"] != "NORMAL"]

m1, m2, m3 = st.columns(3)
m1.metric(L["total"], len(labs)); m2.metric("✅ " + L["n_ok"], len(ok)); m3.metric("⚠️ " + L["n_bad"], len(bad))


def table(rows):
    import pandas as pd
    df = pd.DataFrame([{L["test"]: r["test"], L["value"]: f"{r['value']:g} {r['unit']}",
                        L["rng"]: f"{r['low']:g} - {r['high']:g}", L["status"]: L[r["status"]]} for r in rows])
    colors = {"HIGH": "background-color:#ffd6d6;color:#b00020;font-weight:bold",
              "LOW": "background-color:#ffe9c7;color:#a05a00;font-weight:bold"}
    return df.style.apply(lambda r: [colors.get(rows[r.name]["status"], "")] * len(r), axis=1)


st.subheader("1. " + L["summary"]); st.info(a["summary"])
st.subheader("2. ✅ " + L["normal"])
if ok: st.dataframe(table(ok), hide_index=True, use_container_width=True)
st.subheader("3. ⚠️ " + L["abnormal"])
if bad: st.dataframe(table(bad), hide_index=True, use_container_width=True)
else: st.success(L["none_bad"])
st.subheader("4. " + L["concerns"])
for c in a["concerns"]: st.warning(f"**{c.get('test', '')}**: {c.get('meaning', '')}")
if not a["concerns"]: st.write(L["none_c"])
st.subheader("5. " + L["recs"])
for r in L["static_recs"] + a["recs"]: st.markdown(f"- {r}")

c1, c2 = st.columns(2)
if c1.button(L["listen"]):
    try:
        with st.spinner("..."):
            ss.audio[key] = speak(speech_text(L, labs, a), L["code"])
    except Exception as ex:
        st.warning(f"Voice failed (needs internet): {ex}")
if key in ss.audio:
    st.audio(ss.audio[key], format="audio/mp3")
try:
    c2.download_button(L["pdf"], make_pdf(L, labs, a), "medical_report_analysis.pdf", "application/pdf")
except Exception as ex:
    c2.warning(f"PDF failed: {ex}")