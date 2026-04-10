from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated, Optional, Literal

# ------------------
# Global Agent State
# ------------------


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

    intent: Optional[str]
    mode: Literal["normal", "collecting_lead", "end"] = "normal"
    retrieved_context: Optional[str]

    name: Optional[str]
    email: Optional[str]
    platform: Optional[str]
