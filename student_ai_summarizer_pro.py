# ================================ #
#   Student AI Summarizer — Pro    #
#   (M1-optimized, all backends)   #
# ================================ #

import os, io, re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import streamlit as st

# ---- SSL: avoid certificate issues everywhere ----
try:
    import certifi
    os.environ["SSL_CERT_FILE"] = certifi.where()
except Exception:
    pass

# ---------------- Lazy imports (optional deps) ----------------
def _lazy_import(mod_name, pip_hint=None, attr=None):
    try:
        mod = __import__(mod_name, fromlist=[attr] if attr else [])
        return getattr(mod, attr) if attr else mod
    except Exception as e:
        if pip_hint:
            st.warning(f"Optional dependency '{mod_name}' missing. Install: {pip_hint}")
        return None

pdfplumber = _lazy_import("pdfplumber", "pip install pdfplumber")
docx_mod   = _lazy_import("docx", "pip install python-docx")
PIL        = _lazy_import("PIL", "pip install pillow")
pytesseract= _lazy_import("pytesseract", "pip install pytesseract")

openai_mod = _lazy_import("openai", "pip install openai")
genai_mod  = _lazy_import("google.generativeai", "pip install google-generativeai")
ollama_mod = _lazy_import("ollama", "pip install ollama")

transformers = _lazy_import("transformers", "pip install transformers")
torch        = _lazy_import("torch", "pip install torch")

# ---------------- Streamlit config ----------------
st.set_page_config(page_title="Student AI Summarizer — Pro", layout="wide")
st.title("📘 Student AI Summarizer — Pro")
st.caption("Built by Alok Mohanty — Fast, student-friendly summarization with online & offline engines.")

# ---------------- Sidebar settings ----------------
with st.sidebar:
    st.header("⚙️ Settings")

    backend = st.selectbox(
        "Choose Engine",
        [
            "OpenAI: GPT-4o",
            "OpenAI: GPT-4o-mini (fast)",
            "Gemini: 1.5 Flash (fast)",
            "Gemini: 1.5 Pro",
            "Ollama: llama3.2:3b-instruct-q4_K_M (snappy)",
            "Ollama: mistral:instruct-q4_K_M (balanced)",
            "Ollama: qwen2.5:3b-instruct-q4_K_M (snappy)",
            "HF: distilbart-cnn (M1 MPS)",
            "Local Extractive (no downloads)"
        ]
    )

    openai_key = st.text_input("🔑 OpenAI API Key", type="password")
    gemini_key = st.text_input("🔑 Google Gemini API Key", type="password")

    bullets = st.slider("Bullet points", 3, 10, 5)
    tone = st.selectbox("Tone", ["Concise academic", "Exam-focused", "Beginner-friendly", "Research-summary"])
    temperature = st.slider("Creativity (temp)", 0.0, 1.0, 0.2)

    st.divider()
    st.subheader("⚡ Performance")
    chunk_chars = st.slider("Chunk size (chars)", 2000, 12000, 4000, 500)
    max_chunks  = st.slider("Max chunks", 1, 10, 3)
    parallel_workers = st.slider("Parallel workers (cloud engines)", 1, 8, 6)

# ---------------- Local extractive summarizer ----------------
_STOP = {
    "a","an","and","are","as","at","be","but","by","for","if","in","into","is","it","no","not",
    "of","on","or","such","that","the","their","then","there","these","they","this","to","was",
    "will","with","you","your","from","have","has","had","were","been","being","we","i","he","she",
    "them","our","his","her"
}
_SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z(])')

def _tok(text): 
    return re.findall(r"[A-Za-z']+", text.lower())

def summarize_local_extractive(text: str, k: int) -> str:
    text = (text or "").strip()
    if not text: return "No content found."
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    if not sents: return "No sentences found."
    if len(sents) <= k:
        return "\n".join(f"{i+1}. {s}" for i, s in enumerate(sents))
    words = _tok(" ".join(sents))
    freqs = Counter(w for w in words if w not in _STOP and len(w) > 2)
    if not freqs:
        return "\n".join(f"{i+1}. {s}" for i, s in enumerate(sents[:k]))
    maxf = max(freqs.values())
    for w in list(freqs.keys()):
        freqs[w] /= maxf
    scores = []
    for s in sents:
        ws = _tok(s)
        denom = max(len(ws), 1)
        scores.append(sum(freqs.get(w,0) for w in ws) / denom)
    top = sorted(range(len(sents)), key=lambda i: scores[i], reverse=True)[:k]
    top.sort()
    return "\n".join(f"{i+1}. {sents[j]}" for i, j in enumerate(top))

# ---------------- Utilities ----------------
def chunk_text(text: str, size: int):
    t = " ".join((text or "").split())
    return [t[i:i+size] for i in range(0, len(t), size)]

@st.cache_data(show_spinner=False)
def cached_extract_text(file_bytes: bytes, filename: str) -> str:
    """Cache heavy extraction so reruns are instant."""
    from io import BytesIO
    buf = BytesIO(file_bytes)
    buf.name = filename
    return extract_text_from_upload(buf)

def extract_text_from_upload(fh):
    # fh may be a BytesIO with .name set
    name = (getattr(fh, "name", "") or "").lower()
    if name.endswith(".pdf"):
        if not pdfplumber:
            st.error("pdfplumber not installed.")
            return ""
        with pdfplumber.open(fh) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    elif name.endswith(".docx"):
        if not docx_mod:
            st.error("python-docx not installed.")
            return ""
        doc = docx_mod.Document(fh)
        return "\n".join(p.text for p in doc.paragraphs)
    elif name.endswith((".png",".jpg",".jpeg")):
        if not (PIL and pytesseract):
            st.error("Pillow/pytesseract not installed.")
            return ""
        img = PIL.Image.open(fh)
        return pytesseract.image_to_string(img)
    else:
        # txt / md
        try:
            return fh.read().decode("utf-8", errors="ignore")
        except Exception:
            fh.seek(0)
            return fh.read().decode("utf-8", errors="ignore")

def summarize_chunks_parallel(chunks, summarize_fn, max_workers=6):
    results = [None] * len(chunks)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(summarize_fn, ch): i for i, ch in enumerate(chunks)}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                results[i] = f"(error on chunk {i+1}: {e})"
    return results

# ---------------- Backends ----------------
def summarize_openai(text: str, model_name: str):
    if not openai_mod:
        return summarize_local_extractive(text, bullets)
    if not openai_key:
        st.info("Add OpenAI key in sidebar. Using Local Extractive.")
        return summarize_local_extractive(text, bullets)
    try:
        client = openai_mod.OpenAI(api_key=openai_key)
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role":"system","content":f"You summarize in '{tone}' tone with exactly {bullets} bullet points."},
                {"role":"user","content": text}
            ],
            temperature=temperature,
            max_tokens=900
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        st.warning(f"OpenAI failed: {e}")
        return summarize_local_extractive(text, bullets)

def summarize_gemini(text: str, model_name: str):
    if not genai_mod:
        return summarize_local_extractive(text, bullets)
    if not gemini_key:
        st.info("Add Gemini key in sidebar. Using Local Extractive.")
        return summarize_local_extractive(text, bullets)
    try:
        genai_mod.configure(api_key=gemini_key)
        model = genai_mod.GenerativeModel(model_name)
        prompt = f"Summarize into {bullets} bullet points, tone: {tone}.\n\n{text}"
        r = model.generate_content(prompt)
        return (getattr(r, "text", "") or "").strip() or summarize_local_extractive(text, bullets)
    except Exception as e:
        st.warning(f"Gemini failed: {e}")
        return summarize_local_extractive(text, bullets)

def summarize_ollama(text: str, model_tag: str):
    if not ollama_mod:
        st.info("Install Ollama & pull models (e.g., `ollama pull mistral:instruct-q4_K_M`). Using Local Extractive.")
        return summarize_local_extractive(text, bullets)
    try:
        r = ollama_mod.chat(
            model=model_tag,
            messages=[
                {"role":"system","content":f"Summarize in '{tone}' tone with exactly {bullets} bullet points."},
                {"role":"user","content": text}
            ],
            options={
                "num_predict": 220,    # shorter outputs = faster
                "num_ctx": 1536,       # smaller context = faster
                "temperature": 0.2,
                "top_p": 0.9,
                # "num_thread": 6,     # you can pin threads if you want
            }
        )
        return r["message"]["content"].strip()
    except Exception as e:
        st.warning(f"Ollama failed: {e}")
        return summarize_local_extractive(text, bullets)

_hf_pipeline = None
def _load_hf():
    """Load a faster Hugging Face summarizer (DistilBART), using MPS on M1 if available."""
    global _hf_pipeline
    if _hf_pipeline is not None:
        return _hf_pipeline
    if not transformers:
        return None
    try:
        from transformers import pipeline
        # DistilBART is faster than BART-large and good quality
        model_name = "sshleifer/distilbart-cnn-12-6"
        # device_map="auto" will use MPS on Apple Silicon if Torch MPS is available
        _hf_pipeline = pipeline("summarization", model=model_name, device_map="auto")
        return _hf_pipeline
    except Exception as e:
        st.warning(f"Transformers init failed: {e}")
        return None

def summarize_hf(text: str):
    pipe = _load_hf()
    if not pipe:
        st.info("Install 'transformers' & 'torch' for HF. Using Local Extractive.")
        return summarize_local_extractive(text, bullets)
    t = text.strip()
    if not t:
        return "No content."
    # keep generation tight for speed
    max_len = max(60, bullets * 28)
    min_len = max(20, bullets * 8)
    try:
        out = pipe(t, max_length=max_len, min_length=min_len, do_sample=False, truncation=True)
        content = out[0]["summary_text"].strip()
        parts = re.split(r'(?<=[.;:])\s+', content)
        parts = [p.strip("-• ").strip() for p in parts if p.strip()]
        if not parts:
            return content
        return "\n".join(f"{i+1}. {p}" for i, p in enumerate(parts[:bullets]))
    except Exception as e:
        st.warning(f"HF summarization failed: {e}")
        return summarize_local_extractive(text, bullets)

def summarize_auto(text: str):
    if backend == "OpenAI: GPT-4o":
        return summarize_openai(text, "gpt-4o")
    if backend == "OpenAI: GPT-4o-mini (fast)":
        return summarize_openai(text, "gpt-4o-mini")
    if backend == "Gemini: 1.5 Flash (fast)":
        return summarize_gemini(text, "gemini-1.5-flash")
    if backend == "Gemini: 1.5 Pro":
        return summarize_gemini(text, "gemini-1.5-pro")
    if backend == "Ollama: llama3.2:3b-instruct-q4_K_M (snappy)":
        return summarize_ollama(text, "llama3.2:3b-instruct-q4_K_M")
    if backend == "Ollama: mistral:instruct-q4_K_M (balanced)":
        return summarize_ollama(text, "mistral:instruct-q4_K_M")
    if backend == "Ollama: qwen2.5:3b-instruct-q4_K_M (snappy)":
        return summarize_ollama(text, "qwen2.5:3b-instruct-q4_K_M")
    if backend == "HF: distilbart-cnn (M1 MPS)":
        return summarize_hf(text)
    return summarize_local_extractive(text, bullets)

# ---------------- UI ----------------
tab1, tab2 = st.tabs(["🗂 Upload / Capture", "🧾 Summary"])

with tab1:
    uploaded = st.file_uploader("Upload PDF / DOCX / TXT / Image", type=["pdf","docx","txt","md","png","jpg","jpeg"])
    st.write("or")
    text_input = st.text_area("Paste text")
    st.write("or")
    img_cap = st.camera_input("Take a picture (OCR)")

    extracted = ""
    if uploaded:
        # cache extraction for speed on reruns
        extracted = cached_extract_text(uploaded.read(), uploaded.name)
    elif img_cap and PIL and pytesseract:
        image = PIL.Image.open(io.BytesIO(img_cap.getvalue()))
        extracted = pytesseract.image_to_string(image)
    elif text_input.strip():
        extracted = text_input.strip()

    if extracted:
        st.subheader("📜 Extracted preview")
        st.write(extracted[:1200] + ("..." if len(extracted) > 1200 else ""))

        # Chunking
        chunks = chunk_text(extracted, chunk_chars)
        if len(chunks) > max_chunks:
            st.info(f"Limiting chunks from {len(chunks)} → {max_chunks}")
            chunks = chunks[:max_chunks]

        if st.button("🚀 Summarize"):
            with st.spinner("Summarizing..."):
                # Parallelize for cloud engines; local engines may also benefit
                summaries = summarize_chunks_parallel(chunks, summarize_auto, max_workers=parallel_workers)
                st.success("Chunk summaries ready. Merging…")
                merged = summarize_auto("\n\n".join(summaries))
                st.session_state.summary = merged
            st.success("✅ Done — see Summary tab.")

with tab2:
    st.header("🧾 Final Summary")
    if "summary" in st.session_state:
        st.markdown(st.session_state.summary)
        st.download_button("⬇️ Download .txt", st.session_state.summary, file_name="summary.txt")
    else:
        st.info("No summary yet — upload/capture/paste text in the first tab.")

st.markdown("---")
st.caption("© 2025 — Built by Alok Mohanty for students. Optimized for Apple Silicon (M1).")
