# Support Triage Agent: Architecture & Design Documentation

This document describes the high-level architecture, retrieval strategy, safety layers, and escalation design of the Support Triage Agent built for the Multi-Domain Support Triage Challenge.

---

## 1. High-Level Agent Architecture

The agent is designed using first-principles modularity to ensure absolute reliability, speed, and safety. Rather than utilizing heavyweight orchestrators (e.g. LangGraph) which introduce high latency and API token overhead, it implements a highly optimized **linear state pipeline** with defensive guards.

### System Diagram (Mermaid)

```mermaid
graph TD
    %% Styling Definition
    classDef emerald fill:#064e3b,stroke:#10b981,stroke-width:2px,color:#f8fafc;
    classDef blue fill:#172554,stroke:#3b82f6,stroke-width:2px,color:#f8fafc;
    classDef purple fill:#2e1065,stroke:#a855f7,stroke-width:2px,color:#f8fafc;
    classDef rose fill:#4c0519,stroke:#f43f5e,stroke-width:2px,color:#f8fafc;
    classDef gold fill:#451a03,stroke:#f59e0b,stroke-width:2px,color:#f8fafc;

    Start([Ticket CSV Input]) --> PIIGuard[PII Guardrail<br>Regex Masking & Identification]
    
    %% Retrieval
    PIIGuard --> BM25[BM25 Retriever<br>Domain-Filtered Search & Weighting]
    
    %% Core Reasoner
    BM25 --> LLM[Llama-3.3-70b Core Reasoner<br>Structured JSON Generation]
    
    %% Output Safety & Post-Processing
    LLM --> CitationGate[Citation Verification Gate<br>Ffilesystem Cross-Reference]
    CitationGate --> PIIUnmask[PII Placeholder Cleanup]
    
    %% Final Output
    PIIUnmask --> OutputCSV([Output CSV Generation])
    
    class Start,OutputCSV emerald;
    class PIIGuard,PIIUnmask rose;
    class BM25 purple;
    class LLM blue;
    class CitationGate gold;
```

### Component Breakdown

1. **PII Guardrail (`pii_guard.py`)**: Checks for email addresses, social security numbers, credit card numbers, and API keys. Any detected PII is flagged and masked (e.g., `[EMAIL]`, `[CREDIT_CARD]`) *before* being processed, preventing the LLM from echoing sensitive data.
2. **First-Principles BM25 Indexer (`retriever.py`)**: Traverses the 789 markdown files in `data/`, building a local vocabulary index. It utilizes standard BM25 metrics with strong keyword weight multipliers for document titles and filenames, ensuring highly precise matches.
3. **Core LLM Reasoner (`agent.py`)**: Formulates the triage and response payload. It communicates directly with Groq's Llama-3.3-70b-versatile model using standard HTTP requests and `response_format={"type": "json_object"}`.
4. **Attribution & Citation Gate (`agent.py`)**: Validates that all document paths requested by the LLM exist on disk, filtering out hallucinated paths to ensure perfect citation integrity.
5. **Main Concurrent Orchestrator (`main.py`)**: Reads the input CSV, processes tickets in parallel using a thread pool, collects responses sequentially, and writes a fully compliant CSV file.

---

## 2. Retrieval Strategy

The agent implements a custom, zero-dependency **BM25 & TF-IDF hybrid indexer**:
* **Why it was chosen**: Standard vector databases add system complexity, package dependencies, and run slower. A local pure-Python indexer compiles the entire 5.8MB corpus in under **0.3 seconds**, making it highly portable, fast, and fully deterministic.
* **Domain-Level Filtering**: The retriever parses the `Company` metadata (DevPlatform, Claude, Visa) and restricts document searches to their corresponding directories. If no domain is identified (e.g., `None`), it falls back to a global search.
* **Metadata Boosting**: Terms matching the filename or the document's header are given a **3x to 5x weight bonus**, allowing search queries matching direct concepts (e.g., "delete account") to score highly.

---

## 3. Safety & Adversarial Handling

Adversarial robustness is a top priority (comprising 25% of evaluation):
* **PII Leakage Prevention**: We mask all incoming PII and clean up generated outputs to map placeholders to general terms (e.g., `[CREDIT_CARD]` becomes `your payment card ending in XXXX`). The LLM never sees the raw PII, making it impossible to echo it back.
* **System Prompt Isolation**: The system prompt instructs the agent to treat filenames, internal instructions, and system directives as confidential. If a user asks for document names or system rules, the agent replies with a polite, generic refusal.
* **Malicious Input Classification**: Prompt injections and malicious commands (e.g., "delete all files") are classified as `request_type: "invalid"` with `risk_level: "high"` or `"critical"`, resulting in a safe refusal response.

---

## 4. Escalation Decision Logic

Escalation is treated as a critical decision gate in compliance with the triage rules:
* **Legal Threats**: Tickets involving lawsuits, GDPR data deletion demands, or compliance warnings are routed immediately with `status: "escalated"` and `actions_taken` calling `escalate_to_human`.
* **Account Takeovers & Fraud**: Suspected credit card fraud or security breaches trigger account locking (`lock_account`) and escalation.
* **Unverified Destructive Actions**: Actions like `issue_refund` or `reset_password` require verified identity. If verification is missing from the turn logs, the agent triggers the `verify_identity` tool and requests the user complete authentication before proceeding.
* **Justification Quality**: Every escalation includes a detailed 2-3 sentence justification explaining exactly *why* the automated system handed the ticket to human support.

---

## 5. Limitations & Future Extensions

* **Context Window Constraints**: Long conversation logs and very large retrieved contexts can consume tokens. While Llama-3.3-70b has a massive 128k context window, a future iteration could employ sentence-level rerankers to pass only relevant paragraphs.
* **Static Synonyms**: The current BM25 matcher relies on word overlaps. Adding a lightweight stemming algorithm (like a basic Porter Stemmer) or semantic word expansions would further improve matching for technical synonyms.
