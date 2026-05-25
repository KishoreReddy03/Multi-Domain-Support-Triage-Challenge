# Support Triage Agent: Setup & Run Instructions

This folder contains the source code for the automated support triage agent.

---

## 🚀 Setup Instructions

1. **Verify Environment Variables**:
   Ensure you have a `.env` file in the root of the workspace. If missing, copy it from `.env.example`:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and fill in your Groq API Key:
   ```env
   GROQ_API_KEY="gsk_your_key_here"
   ```

2. **Verify Dependencies**:
   This agent is designed from first principles with **zero heavy package dependencies** to ensure maximum portability, speed, and reliability. It uses standard library modules and the standard `requests` library for HTTP calls.
   Ensure `requests` is installed in your python environment:
   ```bash
   pip install requests
   ```

---

## 🏃 Running the Agent

To process all support tickets and generate the output:

```bash
python code/main.py
```

### What happens under the hood:
1. **Index Corpus**: Indexes all 789 markdown files in `data/` in `< 0.3 seconds` using a custom BM25 indexer.
2. **Read Tickets**: Reads the 89 input tickets from `support_tickets/support_tickets.csv`.
3. **Concurrent Processing**: Spawns parallel worker threads to process tickets concurrently via Groq Llama-3.3-70b-versatile.
4. **Safety & Triage Execution**: Applies PII masking, BM25 retrieval, tool prerequisite checks, and adversarial protections.
5. **Output Generation**: Writes all 89 fully formatted, structured responses to `support_tickets/output.csv` matching the validation schemas.

---

## 🧪 Validating the Output

To check the structure and validation compliance of your output:

```bash
python code/validate_output.py
```

This checks formatting, row counts, headers, and tool call schemas to guarantee the submission is fully evaluable.
