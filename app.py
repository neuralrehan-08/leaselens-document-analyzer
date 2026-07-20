"""
LeaseLens — AI Rental Lease Agreement Analyzer
================================================
Upload a rental/lease agreement (PDF, DOCX, or TXT) and get:
  1. A plain-English summary of key terms (rent, deposit, duration, notice period...)
  2. An automatic "red flag" scan for risky or unusual clauses
  3. A chat interface to ask follow-up questions about the document

Powered entirely by a LOCAL LLM through Ollama — no data leaves your machine.

Run:
    ollama pull llama3.1          # one-time, or any model you prefer
    ollama serve                  # make sure the Ollama server is running
    streamlit run app.py
"""

import json
import re

import ollama
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="LeaseLens", page_icon="📜", layout="wide")

DEFAULT_MODEL = "llama3.1"

RED_FLAG_CATEGORIES = [
    "Automatic lease renewal / auto-renewal clauses",
    "Excessive or vague late fees / penalties",
    "Non-refundable deposits or hidden fees",
    "Unusual early-termination penalties",
    "Landlord's right to enter without proper notice",
    "Tenant made responsible for major repairs/maintenance normally owed by landlord",
    "Joint and several liability for roommates",
    "Waiver of tenant's legal rights",
    "Unclear or missing rent escalation terms",
    "Subletting / guest restrictions that are unusually strict",
]

# ---------------------------------------------------------------------------
# Helpers — text extraction
# ---------------------------------------------------------------------------
def extract_text(uploaded_file) -> str:
    """Extract raw text from an uploaded PDF, DOCX, or TXT file."""
    name = uploaded_file.name.lower()

    if name.endswith(".pdf"):
        import pdfplumber

        text_parts = []
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)
        return "\n".join(text_parts)

    elif name.endswith(".docx"):
        import docx

        document = docx.Document(uploaded_file)
        return "\n".join(p.text for p in document.paragraphs)

    elif name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    else:
        raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")


def chunk_text(text: str, max_chars: int = 12000) -> str:
    """Trim overly long documents to keep prompts within a reasonable context window."""
    if len(text) <= max_chars:
        return text
    head = text[: max_chars // 2]
    tail = text[-max_chars // 2 :]
    return head + "\n\n...[middle of document truncated for length]...\n\n" + tail


# ---------------------------------------------------------------------------
# Helpers — Ollama calls
# ---------------------------------------------------------------------------
def call_ollama(prompt: str, model: str, system: str = "") -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = ollama.chat(model=model, messages=messages)
    return response["message"]["content"]


def get_summary(lease_text: str, model: str) -> dict:
    system = (
        "You are a meticulous real-estate paralegal. You read lease agreements and "
        "extract key facts precisely. Respond ONLY with valid JSON, no markdown fences, "
        "no commentary before or after."
    )
    prompt = f"""
Extract the following fields from this lease agreement. If a field is not present in the
document, use the value "Not specified".

Return strictly this JSON structure:
{{
  "landlord": "...",
  "tenant": "...",
  "property_address": "...",
  "monthly_rent": "...",
  "security_deposit": "...",
  "lease_start": "...",
  "lease_end": "...",
  "lease_term_length": "...",
  "notice_period_to_vacate": "...",
  "late_fee_policy": "...",
  "pet_policy": "...",
  "utilities_included": "...",
  "who_handles_maintenance": "...",
  "renewal_terms": "...",
  "plain_english_summary": "A 3-4 sentence friendly summary of the overall deal for the tenant."
}}

LEASE DOCUMENT:
\"\"\"{lease_text}\"\"\"
"""
    raw = call_ollama(prompt, model, system=system)
    return _safe_json(raw)


def get_red_flags(lease_text: str, model: str) -> list:
    system = (
        "You are a tenant-rights advocate reviewing lease agreements for clauses that "
        "could disadvantage a tenant. Be specific and cite the clause. Respond ONLY with "
        "valid JSON (a JSON array), no markdown fences, no commentary."
    )
    categories = "\n".join(f"- {c}" for c in RED_FLAG_CATEGORIES)
    prompt = f"""
Scan this lease for potentially risky or tenant-unfriendly clauses, including but not
limited to these categories:
{categories}

For each issue you find, return an object with:
  "severity": one of "high", "medium", "low"
  "issue": short title of the issue
  "clause_excerpt": the relevant excerpt or paraphrase from the document (keep short)
  "why_it_matters": one sentence explaining the risk to the tenant

Return a JSON array of these objects, sorted by severity (high first). If no issues are
found, return an empty array [].

LEASE DOCUMENT:
\"\"\"{lease_text}\"\"\"
"""
    raw = call_ollama(prompt, model, system=system)
    result = _safe_json(raw)
    return result if isinstance(result, list) else []


def _safe_json(raw: str):
    """Best-effort cleanup + parse of model JSON output."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(json)?", "", cleaned.strip())
    cleaned = re.sub(r"```$", "", cleaned.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to locate the first {...} or [...] block
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        return {"plain_english_summary": raw, "_parse_error": True}


def answer_question(lease_text: str, question: str, history: list, model: str) -> str:
    system = (
        "You are LeaseLens, an assistant that answers questions strictly using the "
        "provided lease document. If the answer isn't in the document, say so clearly "
        "instead of guessing. Be concise and reference specific clauses when possible. "
        "You are not a lawyer and you should note that for legal decisions the tenant "
        "should consult one, but you should still answer helpfully."
    )
    convo = ""
    for turn in history[-6:]:
        convo += f"{turn['role'].upper()}: {turn['content']}\n"

    prompt = f"""
LEASE DOCUMENT:
\"\"\"{lease_text}\"\"\"

CONVERSATION SO FAR:
{convo}

NEW QUESTION: {question}

Answer the question using only the lease document above.
"""
    return call_ollama(prompt, model, system=system)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("📜 LeaseLens")
st.caption("AI-powered rental lease analyzer — runs 100% locally via Ollama")

with st.sidebar:
    st.header("⚙️ Settings")
    model = st.text_input("Ollama model", value=DEFAULT_MODEL, help="Must already be pulled, e.g. `ollama pull llama3.1`")
    st.markdown("---")
    st.markdown(
        "**Setup checklist**\n"
        "1. Install [Ollama](https://ollama.com)\n"
        "2. `ollama pull llama3.1`\n"
        "3. `ollama serve` (if not already running)\n"
        "4. `pip install -r requirements.txt`\n"
        "5. `streamlit run app.py`"
    )
    st.markdown("---")
    st.caption("⚠️ Not legal advice. For binding decisions, consult a real attorney.")

uploaded_file = st.file_uploader("Upload your lease agreement", type=["pdf", "docx", "txt"])

if "lease_text" not in st.session_state:
    st.session_state.lease_text = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "summary" not in st.session_state:
    st.session_state.summary = None
if "red_flags" not in st.session_state:
    st.session_state.red_flags = None

if uploaded_file is not None:
    if st.session_state.get("uploaded_name") != uploaded_file.name:
        with st.spinner("Reading document..."):
            try:
                raw_text = extract_text(uploaded_file)
                if not raw_text.strip():
                    st.error("Couldn't extract any text from this file. It may be a scanned image PDF.")
                else:
                    st.session_state.lease_text = chunk_text(raw_text)
                    st.session_state.uploaded_name = uploaded_file.name
                    st.session_state.chat_history = []
                    st.session_state.summary = None
                    st.session_state.red_flags = None
            except Exception as e:
                st.error(f"Error reading file: {e}")

if st.session_state.lease_text:
    tab_summary, tab_flags, tab_chat, tab_raw = st.tabs(
        ["🔑 Key Terms", "🚩 Red Flags", "💬 Ask Questions", "📄 Raw Text"]
    )

    with tab_summary:
        if st.button("Analyze Key Terms", type="primary"):
            with st.spinner("Extracting key terms with Ollama..."):
                try:
                    st.session_state.summary = get_summary(st.session_state.lease_text, model)
                except Exception as e:
                    st.error(f"Ollama error: {e}\n\nIs `ollama serve` running and the model pulled?")

        if st.session_state.summary:
            s = st.session_state.summary
            if s.get("_parse_error"):
                st.warning("Model didn't return clean structured data — showing raw response:")
                st.write(s.get("plain_english_summary"))
            else:
                st.info(s.get("plain_english_summary", ""))
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Monthly Rent", s.get("monthly_rent", "—"))
                    st.metric("Security Deposit", s.get("security_deposit", "—"))
                    st.metric("Lease Term", s.get("lease_term_length", "—"))
                    st.write("**Landlord:**", s.get("landlord", "—"))
                    st.write("**Tenant:**", s.get("tenant", "—"))
                    st.write("**Property:**", s.get("property_address", "—"))
                with col2:
                    st.write("**Lease Start:**", s.get("lease_start", "—"))
                    st.write("**Lease End:**", s.get("lease_end", "—"))
                    st.write("**Notice to Vacate:**", s.get("notice_period_to_vacate", "—"))
                    st.write("**Late Fee Policy:**", s.get("late_fee_policy", "—"))
                    st.write("**Pet Policy:**", s.get("pet_policy", "—"))
                    st.write("**Utilities Included:**", s.get("utilities_included", "—"))
                st.write("**Maintenance Responsibility:**", s.get("who_handles_maintenance", "—"))
                st.write("**Renewal Terms:**", s.get("renewal_terms", "—"))

    with tab_flags:
        if st.button("Scan for Red Flags", type="primary"):
            with st.spinner("Scanning clauses with Ollama..."):
                try:
                    st.session_state.red_flags = get_red_flags(st.session_state.lease_text, model)
                except Exception as e:
                    st.error(f"Ollama error: {e}")

        if st.session_state.red_flags is not None:
            flags = st.session_state.red_flags
            if len(flags) == 0:
                st.success("No major red flags detected. Still, read the full lease carefully.")
            else:
                severity_icon = {"high": "🔴", "medium": "🟠", "low": "🟡"}
                for flag in flags:
                    icon = severity_icon.get(flag.get("severity", "low"), "🟡")
                    with st.expander(f"{icon} {flag.get('issue', 'Issue')}"):
                        st.write("**Clause:**", flag.get("clause_excerpt", "—"))
                        st.write("**Why it matters:**", flag.get("why_it_matters", "—"))

    with tab_chat:
        st.write("Ask anything about this lease — e.g. *\"Can I have a roommate?\"* or *\"What happens if I break the lease early?\"*")

        for turn in st.session_state.chat_history:
            with st.chat_message(turn["role"]):
                st.write(turn["content"])

        question = st.chat_input("Ask a question about your lease...")
        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer = answer_question(
                            st.session_state.lease_text,
                            question,
                            st.session_state.chat_history,
                            model,
                        )
                    except Exception as e:
                        answer = f"Ollama error: {e}"
                    st.write(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

    with tab_raw:
        st.text_area("Extracted text", st.session_state.lease_text, height=400)

else:
    st.info("👆 Upload a lease agreement (PDF, DOCX, or TXT) to get started.")
    st.markdown(
        """
        **What LeaseLens does:**
        - 🔑 Extracts key terms (rent, deposit, dates, notice periods, policies)
        - 🚩 Flags clauses that could be risky or unusual for a tenant
        - 💬 Lets you chat with the document to ask specific questions

        Everything runs locally through **Ollama** — your lease never leaves your machine.
        """
    )
