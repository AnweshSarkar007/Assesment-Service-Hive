from state import AgentState


def route_mode(state: AgentState):
    if state.get("mode") == "collecting_lead":
        return "extract_lead_info"
    elif state.get("mode") == "end":
        return "ended"
    return "detect_intent"


def route_intent(state: AgentState):
    intent = state["intent"]

    if intent == "inquiry":
        return "inquiry_rag"
    elif intent == "high_intent":
        return "extract_lead_info"
    else:
        return "generate_reply"


def route_high_intent(state: AgentState):
    if state.get("name") and state.get("email") and state.get("platform"):
        return "execute_lead_capture"
    else:
        return "collect_lead_info"
