# Social to Lead Agentic Workflow

This project implements a conversational lead-capture agent using LangGraph. It classifies user intent, answers product questions via RAG, collects lead details over multiple turns, and simulates lead submission.

## Demo

<p align="center" width="100%">
  <video src="https://github.com/user-attachments/assets/c767ff8f-702c-4cc9-bcd6-933bb81d1412" width="100%" controls></video>
</p>

## 1. Run Locally

### Prerequisites

- Python 3.14+ (project currently uses a local `env` virtual environment)
- A valid `GROQ_API_KEY`

### Setup

1. Move to the project directory:
   ```bash
   cd Social-to-Lead-Agentic-Workflow
   ```
2. Create and Activate the virtual environment:
   ```bash
   python3 -m venv env
   source env/bin/activate
   ```
3. Install dependencies (if needed):
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file in the project root and set at least:
   ```bash
   GROQ_API_KEY=your_key_here
   ```

### Build/Refresh RAG Index (optional but recommended when docs change)

```bash
python data_ingestion.py
```

### Start the LangGraph app

```bash
langgraph dev
```

The graph entrypoint is configured in `langgraph.json` as `./agent.py:graph`.

## 2. Architecture Explanation

I chose **LangGraph** because this workflow is fundamentally stateful and branching: user conversations can move between greeting, product inquiry, and high-intent lead capture. LangGraph gives explicit node and edge control, which is ideal for deterministic transitions like `route_intent` and `route_high_intent`. It also makes multi-turn collection reliable by preserving mode (`normal`, `collecting_lead`, `end`) and routing from that state. While AutoGen is strong for multi-agent collaboration, this project benefits more from a single, well-defined state machine than from open-ended agent negotiation.

State is managed through a typed `AgentState` (`state.py`) that includes message history, intent, retrieved RAG context, and lead fields (`name`, `email`, `platform`). Each node in `nodes.py` reads and updates this shared state. For example, `detect_intent` writes `intent`, `inquiry_rag` writes `retrieved_context`, `extract_lead_info` incrementally fills lead slots, and `collect_lead_info` sets `mode=collecting_lead` until required fields exist. Routing logic in `routers.py` decides the next node based on current state rather than brittle prompt-only behavior. This architecture separates concerns cleanly: nodes perform work, routers choose flow, and the graph in `agent.py` defines orchestration.

## 3. WhatsApp Deployment via Webhooks

A practical deployment path is **WhatsApp Cloud API (Meta)** with a lightweight webhook service (FastAPI recommended):

1. **Webhook endpoint setup**
   - Expose `GET /webhook` for verification (`hub.challenge` handshake).
   - Expose `POST /webhook` for incoming WhatsApp messages.

2. **Inbound message handling**
   - Parse sender phone number (`wa_id`) and message text.
   - Map `wa_id` to a conversation/thread ID.
   - Invoke the LangGraph graph with the incoming user message and prior state for that thread.

3. **State persistence**
   - Store conversation state externally (Redis/Postgres) keyed by `wa_id` so multi-turn lead collection survives restarts.
   - Optionally persist final captured leads in your CRM.

4. **Outbound response**
   - Read the latest assistant message from graph output.
   - Send it back using Meta Graph API `/{phone-number-id}/messages` endpoint.

5. **Production concerns**
   - Verify webhook signatures and secure secrets.
   - Add idempotency for duplicate webhook events.
   - Add retries/dead-letter handling for failed outbound sends.
   - Log trace IDs to correlate WhatsApp events with LangGraph runs.

This preserves the current graph logic and simply adds a channel adapter around it.
