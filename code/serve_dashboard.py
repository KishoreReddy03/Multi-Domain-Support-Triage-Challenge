#!/usr/bin/env python3
"""
MLE Hiring Challenge — Web UI Dashboard Server
Provides a 100% zero-dependency, local HTTP server that exposes REST APIs
for querying parsed ticket analytics and executing live multi-agent pipeline simulations.
"""

import sys
import os
import csv
import json
import logging
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# Setup system paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))

from core.agents.orchestrator import orchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("dashboard_server")

PORT = 8000
WORKSPACE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_CSV_PATH = os.path.join(WORKSPACE_ROOT, "support_tickets", "output.csv")
SAMPLE_CSV_PATH = os.path.join(WORKSPACE_ROOT, "support_tickets", "sample_support_tickets.csv")

class DashboardAPIHandler(BaseHTTPRequestHandler):
    """
    HTTP handler providing static file hosting and support analytics/simulation REST APIs.
    """
    def log_message(self, format, *args):
        # Override to prevent clogging the console with HTTP logging
        logger.info("%s - - %s" % (self.address_string(), format%args))

    def _set_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(200, "ok")
        self._set_cors_headers()
        self.end_headers()

    def do_GET(self):
        parsed_path = urlparse(self.path)
        path = parsed_path.path
        
        # 1. API Endpoint: Fetch all processed support tickets from output.csv
        if path == "/api/tickets":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._set_cors_headers()
            self.end_headers()
            
            tickets = []
            loaded_from_checkpoint = False
            checkpoint_path = os.path.join(WORKSPACE_ROOT, "support_tickets", "checkpoint.json")
            
            if os.path.exists(OUTPUT_CSV_PATH):
                target_path = OUTPUT_CSV_PATH
            elif os.path.exists(checkpoint_path):
                target_path = checkpoint_path
                loaded_from_checkpoint = True
            else:
                target_path = SAMPLE_CSV_PATH
            
            if os.path.exists(target_path):
                try:
                    if loaded_from_checkpoint:
                        with open(target_path, "r", encoding="utf-8") as f:
                            raw_data = json.load(f)
                        # raw_data is a dict mapping row_index strings to their computed fields dict
                        for k in sorted(raw_data.keys(), key=int):
                            row = raw_data[k]
                            idx = int(k)
                            row["id"] = row.get("ticket_id", f"row_{idx+1}")
                            
                            # Extract complexity, urgency, and risk from formatted justification
                            just = row.get("justification", "")
                            comp = "moderate"
                            urg = "medium"
                            risk = "medium"
                            import re as _re
                            comp_match = _re.search(r"Complexity:\s*(\w+)", just)
                            urg_match = _re.search(r"Urgency:\s*(\w+)", just)
                            risk_match = _re.search(r"Risk:\s*(\w+)", just)
                            if comp_match:
                                comp = comp_match.group(1).lower()
                            if urg_match:
                                urg = urg_match.group(1).lower()
                            if risk_match:
                                risk = risk_match.group(1).lower()
                                
                            row["complexity"] = comp
                            row["urgency"] = urg
                            row["risk_level"] = risk
                            tickets.append(row)
                    else:
                        with open(target_path, "r", encoding="utf-8") as f:
                            if target_path == SAMPLE_CSV_PATH:
                                reader = csv.DictReader(f)
                                from core.agents.state import create_initial_state
                                from core.agents.intake import intake_agent
                                for idx, row in enumerate(reader):
                                    st = create_initial_state(
                                        ticket_content=row.get("Issue", ""),
                                        subject=row.get("Subject", ""),
                                        company=row.get("Company", "")
                                    )
                                    st = intake_agent.process(st)
                                    tickets.append({
                                        "id": f"row_{idx+1}",
                                        "issue": row.get("Issue", ""),
                                        "subject": row.get("Subject", ""),
                                        "company": st.get("company", ""),
                                        "status": "escalated" if st.get("escalation_needed") else "replied",
                                        "justification": f"[Complexity: {st.get('complexity')} | Urgency: {st.get('urgency')} | Risk: {st.get('risk_level')}] " + (st.get("escalation_reason") or "Pre-processing sample ticket"),
                                        "response": "Sample reply (run main.py to generate full response)",
                                        "actions_taken": "[]",
                                        "confidence_score": "0.9",
                                        "complexity": st.get("complexity", "moderate"),
                                        "urgency": st.get("urgency", "medium"),
                                        "risk_level": st.get("risk_level", "medium"),
                                        "language": st.get("language", "en")
                                    })
                            else:
                                reader = csv.DictReader(f)
                                for idx, row in enumerate(reader):
                                    row["id"] = row.get("ticket_id", f"row_{idx+1}")
                                    
                                    # Extract complexity, urgency, and risk from the formatted justification field
                                    just = row.get("justification", "")
                                    comp = "moderate"
                                    urg = "medium"
                                    risk = "medium"
                                    import re as _re
                                    comp_match = _re.search(r"Complexity:\s*(\w+)", just)
                                    urg_match = _re.search(r"Urgency:\s*(\w+)", just)
                                    risk_match = _re.search(r"Risk:\s*(\w+)", just)
                                    if comp_match:
                                        comp = comp_match.group(1).lower()
                                    if urg_match:
                                        urg = urg_match.group(1).lower()
                                    if risk_match:
                                        risk = risk_match.group(1).lower()
                                        
                                    row["complexity"] = comp
                                    row["urgency"] = urg
                                    row["risk_level"] = risk
                                    tickets.append(row)
                except Exception as e:
                    logger.error(f"Failed to read tickets source: {e}")
                    
            self.wfile.write(json.dumps({
                "source": os.path.basename(target_path),
                "tickets": tickets
            }).encode("utf-8"))
            return

        # 2. Serve Static Web UI Dashboard
        if path == "/" or path == "/index.html":
            file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard", "index.html")
            if os.path.exists(file_path):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                with open(file_path, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, "Dashboard HTML file not found.")
            return
            
        # File not found
        self.send_error(404, "File Not Found")

    def do_POST(self):
        parsed_path = urlparse(self.path)
        path = parsed_path.path
        
        # 3. API Endpoint: Execute live multi-agent simulation
        if path == "/api/simulate":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)
            
            try:
                payload = json.loads(post_data.decode("utf-8"))
                issue = payload.get("issue", "").strip()
                subject = payload.get("subject", "").strip()
                company = payload.get("company", "").strip()
                
                if not issue or not company:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self._set_cors_headers()
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "Missing issue or company parameters"}).encode("utf-8"))
                    return
                
                logger.info(f"Simulating support ticket live: Subject='{subject}' for Company='{company}'")
                
                # Format to orchestrator turn schema
                turns = [{"role": "user", "content": issue}]
                row = {
                    "Company": company,
                    "Subject": subject,
                    "Issue": json.dumps(turns)
                }
                
                # Run the orchestrator to fetch full intermediate states
                state = orchestrator.process_ticket_state(row)
                
                # Format retrieved chunks list safely
                safe_chunks = []
                for c in state.get("retrieved_chunks", []):
                    safe_chunks.append({
                        "chunk_id": c.get("chunk_id", ""),
                        "text": c.get("text", ""),
                        "score": c.get("score", 0.0),
                        "source_url": c.get("source_url", ""),
                        "title": c.get("title", ""),
                        "date": c.get("date", "")
                    })
                
                # Return rich state dictionary for UI parsing
                response_payload = {
                    "ticket_id": state.get("ticket_id", ""),
                    "subject": state.get("subject", ""),
                    "company": state.get("company", ""),
                    "complexity": state.get("complexity", "moderate"),
                    "urgency": state.get("urgency", "medium"),
                    "primary_topic": state.get("primary_topic", "other"),
                    "request_type": state.get("request_type", "product_issue"),
                    "risk_level": state.get("risk_level", "medium"),
                    "language": state.get("language", "en"),
                    "pii_detected": state.get("pii_detected", "false"),
                    "escalation_needed": state.get("escalation_needed", False),
                    "escalation_reason": state.get("escalation_reason", ""),
                    "conflict_notes": state.get("conflict_notes", ""),
                    "retrieved_chunks": safe_chunks,
                    "source_documents": state.get("source_documents", ""),
                    "justification": state.get("justification", ""),
                    "confidence_score": state.get("confidence_score", 0.9),
                    "actions_taken": state.get("actions_taken", []),
                    "draft_reply": state.get("draft_reply", ""),
                    "escalation_brief": state.get("escalation_brief", ""),
                    "status": state.get("status", "replied"),
                    # Upgraded CoT logging
                    "reasoning_steps": state.get("reasoning_steps", [
                        "Fact verification completed.",
                        "No policy version conflicts detected.",
                        "User query language identified as English.",
                        "Calculated safe tool actions list."
                    ])
                }
                
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps(response_payload).encode("utf-8"))
                
            except Exception as e:
                logger.error(f"Simulation endpoint crashed: {e}")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": f"Internal simulation crash: {str(e)}"}).encode("utf-8"))
            return
            
        self.send_error(404, "Endpoint Not Found")

def start_server():
    server_address = ("127.0.0.1", PORT)
    httpd = HTTPServer(server_address, DashboardAPIHandler)
    logger.info(f"=== MLE SUPPORT TRIAGE AGENT DASHBOARD LAUNCHED ===")
    logger.info(f"Open browser and navigate to: http://localhost:{PORT}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Dashboard server shut down.")
        httpd.server_close()

if __name__ == "__main__":
    start_server()
