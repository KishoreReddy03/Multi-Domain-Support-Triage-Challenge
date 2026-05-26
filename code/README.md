# Multi-Domain Triage Support Agent

A terminal-based support triage agent designed to accurately classify, search, secure, and respond to support tickets across the **DevPlatform**, **Claude**, and **Visa** ecosystems using a robust, serverless, and multi-agent framework.

---

## 1. Setup & Installation

Ensure you have Python 3.10+ installed.

### A. Clone & Install Dependencies
From the repository root, install the required packages:
```bash
pip install -r requirements.txt
```
*(Dependencies are lightweight and zero-dependency focused: `requests` for synchronization, and standard library components for SQLite vector retrieval).*

### B. Environment Configuration
Copy the sample environment file to `.env`:
```bash
cp .env.example .env
```
Open `.env` and configure your API credentials. Never hardcode credentials:
```env
GROQ_API_KEY="your_groq_api_key_here"
```

---

## 2. Ingestion & Index Sync (Scraping)

To synchronize the local SQLite database and hybrid RRF index search space with the 790 documents in the `data/` support guides corpus:
```bash
python code/core/ingestion/incremental_scraper.py
```
*(This parses front-matter, slices sliding-window semantic chunks, extracts and caches global vocabulary IDF weights, and sparse-vector embeds the complete corpus in a matter of seconds, fully offline).*

---

## 3. Running the Support Triage Agent (Reproduction)

To run the agent against `support_tickets/support_tickets.csv` and generate the complete `support_tickets/output.csv` matching the target headers:
```bash
python code/main.py
```
*(This triggers a high-performance concurrent multi-threaded execution utilizing 3 workers and auto-validates formatting compliance using `code/validate_output.py` upon completion).*

---

## 4. Validating Output Format

To manually execute structure validation checking columns, enums, row counts, and JSON formats:
```bash
python code/validate_output.py
```
