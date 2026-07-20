# 📜 LeaseLens — AI Rental Lease Analyzer

A Streamlit app that uses a **local LLM via Ollama** to analyze rental/lease agreements.
Unlike generic "chat with your PDF" tools, LeaseLens is purpose-built for leases:

- **🔑 Key Terms extraction** — rent, deposit, dates, notice periods, pet policy, who
  handles maintenance, renewal terms, etc. — pulled into a structured, scannable view.
- **🚩 Red Flag scanner** — automatically checks the lease against common tenant-risk
  categories (auto-renewal traps, vague late fees, non-refundable deposits, unusual
  liability clauses, restrictive subletting rules, and more) and rates each finding by
  severity.
- **💬 Document chat** — ask free-form questions ("Can I have a dog?", "What's my
  penalty for breaking the lease early?") and get answers grounded in the actual text.

All processing happens **locally** through Ollama — no lease data is sent to any
external API.

## Setup

1. Install [Ollama](https://ollama.com) for your OS.
2. Pull a model (llama3.1 works well; smaller models like `llama3.2` or `mistral` also work):
   ```bash
   ollama pull llama3.1
   ```
3. Make sure the Ollama server is running:
   ```bash
   ollama serve
   ```
4. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Launch the app:
   ```bash
   streamlit run app.py
   ```
6. Open the local URL Streamlit prints (usually `http://localhost:8501`).

## Usage

1. Upload a lease agreement (PDF, DOCX, or TXT).
2. Go to **Key Terms** and click "Analyze Key Terms" for a structured summary.
3. Go to **Red Flags** and click "Scan for Red Flags" to check for risky clauses.
4. Go to **Ask Questions** to chat directly with the document.

## Notes

- If a PDF is a scanned image (no selectable text), text extraction will fail — you'd
  need OCR first (not included in this version).
- The red-flag scan is a helpful first pass, not legal advice. For anything binding,
  consult a real attorney or local tenant-rights organization.
- Swap the model in the sidebar to trade off speed vs. quality (e.g. `llama3.2:3b` for
  speed, `llama3.1:70b` for depth, if you have the hardware).

## Extending it

This same pattern (extract → structured summary → red-flag scan → chat) works for many
other document types — try swapping the categories and prompts to build a warranty
analyzer, insurance policy checker, or freelance contract reviewer.
