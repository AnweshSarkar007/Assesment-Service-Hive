from dotenv import load_dotenv
from phoenix.otel import register
from langgraph.graph import StateGraph, START, END
from state import AgentState
from nodes import (
    detect_intent,
    inquiry_rag,
    extract_lead_info,
    collect_lead_info,
    execute_lead_capture,
    generate_reply,
    ended,
)
from routers import route_mode, route_intent, route_high_intent

load_dotenv()

tracer_provider = register(
    project_name="social-to-lead-agent",
    auto_instrument=True,
)

# --------
# Workflow
# --------

workflow = StateGraph(AgentState)

workflow.add_node("detect_intent", detect_intent)
workflow.add_node("inquiry_rag", inquiry_rag)
workflow.add_node("extract_lead_info", extract_lead_info)
workflow.add_node("collect_lead_info", collect_lead_info)
workflow.add_node("execute_lead_capture", execute_lead_capture)
workflow.add_node("generate_reply", generate_reply)
workflow.add_node("ended", ended)

workflow.add_conditional_edges(
    START,
    route_mode,
    {
        "detect_intent": "detect_intent",
        "extract_lead_info": "extract_lead_info",
        "ended": "ended",
    },
)
workflow.add_conditional_edges(
    "detect_intent",
    route_intent,
    {
        "inquiry_rag": "inquiry_rag",
        "extract_lead_info": "extract_lead_info",
        "generate_reply": "generate_reply",
    },
)
workflow.add_conditional_edges(
    "extract_lead_info",
    route_high_intent,
    {
        "collect_lead_info": "collect_lead_info",
        "execute_lead_capture": "execute_lead_capture",
    },
)
workflow.add_edge("inquiry_rag", "generate_reply")
workflow.add_edge("generate_reply", END)
workflow.add_edge("collect_lead_info", END)
workflow.add_edge("execute_lead_capture", END)
workflow.add_edge("ended", END)

# -----------
# Final Graph
# -----------

graph = workflow.compile()
