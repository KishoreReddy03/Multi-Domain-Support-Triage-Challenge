# Multi-Domain Support Triage Agent Architecture

This document details the first-principles, zero-dependency, and high-performance multi-agent framework built for the **Multi-Domain Support Triage Challenge**.

---

## 1. High-Level System Architecture

Our solution is structured as an **event-driven, state-machine orchestrated multi-agent framework**. It splits the complex triage, search, validation, and generation tasks into specialized, single-responsibility agent nodes.

### Visual Workflow Diagram

```mermaid
graph TD
    A[Incoming Ticket CSV] --> B[Input Guardrail]
    B -->|Injection/Rate Limit Found| C[Auto-Escalate to Human]
    B -->|Clean Ticket| D[Intake Agent]
    
    D -->|Classified State| E{Status Check}
    E -->|Immediate Escalation| C
    E -->|Normal Triage| F[Retrieval Agent]
    
    F -->|Query Guides| G[RRF Hybrid Retriever]
    G -->|Grounded Source Context| H[Drafting Agent]
    
    H -->|Few-Shot Selector| I[Strong LLM Completion]
    I -->|JSON Response Draft| J[Output Guardrail]
    
    J -->|Credential/Profanity Check| K{Safe Response?}
    K -->|No| C
    K -->|Yes| L[Quality Gate Agent]
    
    L -->|Token/Citation Validate| M{Passed Audit?}
    M -->|No| C
    M -->|Yes| N[Status: Replied]
    
    C --> O[Escalation Agent]
    O --> P[Structured Human Briefing]
    
    N --> Q[Output CSV Row]
    P --> Q
```

---

## 2. Component Design & Multi-Agent Node Roles

### A. Pre-Processing: Input Guardrail (`InputGuard`)
* **Role**: Sanitizes raw ticket logs, detects direct prompt injections (heuristic regular expressions), strips executable script tags, and handles sliding-window in-memory rate limiting.
* **PII Redaction**: Leverages pre-compiled regular expressions to scrub Credit Cards, SSNs, and API credentials from customer prompts, ensuring the core LLM never processes raw secrets.

### B. Node 0: Intake Agent (`IntakeAgent`)
* **Role**: Runs ticket taxonomy classification via Llama-3.1-8b-instant.
* **Fields Populated**: `complexity`, `urgency`, `request_type` (product_issue, feature_request, bug, invalid), `risk_level`, `pii_detected`, and `language`.
* **Early Escalation Gate**: Flags highly critical situations (such as active legal threats, corporate account takeover reports, data breaches, and password resets on suspect compromised accounts) to bypass downstream synthesis and escalate directly to human review.

### C. Node 1: Retrieval Agent (`RetrievalAgent`)
* **Role**: Converts state variables into optimal keyword search queries, targeting our locally-cached support documentation index.
* **Skipped**: Bypasses execution if the Intake Agent has already tripped the escalation state, saving compute time and API credits.

### D. Node 2: Drafting Agent (`DraftingAgent`)
* **Role**: Acts as the principal reasoning engine (running Llama-3.3-70b-versatile).
* **Intelligence Layer**: Dynamically selects domain-specific (Visa, Claude, DevPlatform) and task-specific gold-standard responses via the `FewShotSelector`, teaching the LLM the correct formatting, tool boundaries, and citation styles by demonstration.
* **Tool Validation**: Automatically executes internal rules to invoke one or more of the 6 available operations (e.g. `issue_refund`, `lock_account`, `verify_identity`, `modify_subscription`) in the `actions_taken` JSON list, strictly requiring OTP identity verification before executing destructive billing or security modifications.

### E. Post-Processing: Output Guardrail (`OutputGuard`)
* **Role**: Audits the drafted response against profanity, competitors' comparative advertising, and credential leakage.
* **Deterministic Grounding Gate**: Performs a verbatim lookup verifying that all snake_case or camelCase parameters mentioned in the draft exist in the source guides to prevent halluncinations.

### F. Node 3: Quality Gate Agent (`QualityGateAgent`)
* **Role**: Performs a final, comprehensive structural audit, enforcing citation validity and ensuring that raw PII masking placeholders (e.g. `[EMAIL]`) are translated into generic, polished terminology (e.g. `your email address`).
* **Fallback Override**: In case of verbatim validation failures, it upgrades the status to `escalated` and generates a warning payload for human review.

### G. Node 4: Escalation Agent (`EscalationAgent`)
* **Role**: In cases of system crashes, security violations, or high-risk topics, it wraps the response in a highly structured Markdown briefing detailing:
  1. The exact reason for the escalation.
  2. The priority classification.
  3. The recommended human action and the relevant department (Billing, Technical, Security, Legal).

---

## 3. Retrieval Strategy

To comply with 100% offline, serverless, and fast execution requirements, we built an elegant **Local Hybrid RRF Search Engine**:
1. **BM25 Retriever**: A pure Python implementation of the Okapi BM25 ranking algorithm, applying TF-IDF scaling and length normalization (`k1=1.5`, `b=0.75`) to index document headings and text contents.
2. **Local Vector Retriever**: Pre-computes sparse TF-IDF document vectors across the entire 790-file corpus during sync. Cosine similarity is calculated locally on the fly using sparse dot products of the query and document vocabulary weights.
3. **Reciprocal Rank Fusion (RRF)**: Merges keyword and semantic lists, scoring documents using the formula:
   $$RRF(d) = \sum_{m \in M} \frac{1}{60 + r_m(d)}$$
   This guarantees that documents with high relevance in both sparse and keyword search are surface-prioritized, yielding 4 highly grounded guide chunks.

---

## 4. Safety, Adversarial & Resiliency Shield

* **Deterministic LLM Output**: Pinned model temperatures at `0.0` and structured output using `response_format={"type": "json_object"}`.
* **Adversarial Sanitization**: Prompt injections or instructions containing unsafe scripts are flagged pre-processing, causing the ticket status to transition directly to `escalated` and bypass the LLM entirely.
* **In-Memory Circuit Breaker**: Wraps the Groq API completion caller. If the external API suffers rate limits or timeout crashes for 5 consecutive attempts, the circuit transitions to `OPEN`, immediately serving a professional degraded-mode fallback and auto-escalating tickets to prevent downstream hangs.

---

## 5. Limitations & Failure Modes

1. **Static Regex Constraints**: Heuristic prompt injection matches might bypass highly complex, semantic multi-step conversational jailbreaks. In production, this would be hardened using Llama Guard or similar lightweight classification models.
2. **Vocabulary Cold Starts**: Since document TF-IDF vectors rely on global IDF weights, the database holds a frozen vocabulary of 18,391 unique terms. If support documentation receives massive updates, the scraper re-calculates the global vocabulary dynamically.
3. **No Direct State Persistence Across Sessions**: In-memory rate limits and circuit breaker states reset when the batch script terminates.
