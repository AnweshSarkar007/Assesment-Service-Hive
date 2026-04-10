from langchain_core.messages import BaseMessage, SystemMessage, AIMessage, ToolMessage
from typing import Optional, Literal
from pydantic import BaseModel
from langchain.chat_models import init_chat_model
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from state import AgentState
from tools import mock_lead_capture
from uuid import uuid4

# ----------
# Global LLM
# ----------

llm = init_chat_model(model="llama-3.1-8b-instant", model_provider="groq")


# --------------
# Output Schemas
# --------------


class IntentOutput(BaseModel):
    intent: Literal["greeting", "inquiry", "high_intent"]


class LeadInfo(BaseModel):
    name: Optional[str]
    email: Optional[str]
    platform: Optional[str]


# --------------
# RAG utilities
# --------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2", cache_folder="./hf_cache"
)
vectorstore = FAISS.load_local(
    "faiss_index", embeddings, allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ---------------
# LangGraph Nodes
# ---------------


def extract_message_content(message: BaseMessage):
    content = message.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )

    return str(content)


def detect_intent(state: AgentState):
    intent_structured_llm = llm.bind(temperature=0).with_structured_output(IntentOutput)
    message = extract_message_content(state["messages"][-1])
    prompt = f"""
    Classify the user's intent into ONE of the following categories:

    - greeting → casual messages like hi, hello
    - inquiry → asking about product, pricing, features
    - high_intent → user wants to buy, sign up, or try the product

    User message:
    "{message}"

    Return only the correct category.
    """
    result = intent_structured_llm.invoke(prompt)

    return {"intent": result.intent}


def inquiry_rag(state: AgentState):
    query = extract_message_content(state["messages"][-1])
    docs = retriever.invoke(query)

    context = "\n\n".join([f"""
        Section: {doc.metadata}
        Content: {doc.page_content}
        """ for doc in docs])

    return {"retrieved_context": context}


def extract_lead_info(state: AgentState):
    lead_structured_llm = llm.bind(temperature=0).with_structured_output(LeadInfo)
    message = extract_message_content(state["messages"][-1])

    prompt = f"""
    Extract the following details from the user message if present:
    - name
    - email
    - platform (YouTube, Instagram, etc.)

    Rules:
    - ONLY extract values if they are explicitly mentioned
    - DO NOT guess or infer
    - If a value is missing, return null
    - NEVER return "unknown", "N/A", null or placeholders

    Examples:

    Message: "Hi"
    Output:
    {{"name": null, "email": null, "platform": null}}

    Message: "I'm Aman, my email is aman@gmail.com"
    Output:
    {{"name": "Aman", "email": "aman@gmail.com", "platform": null}}


    Message:
    "{message}"
    """

    result = lead_structured_llm.invoke(prompt)
    return {
        "name": result.name or state.get("name"),
        "email": result.email or state.get("email"),
        "platform": result.platform or state.get("platform"),
    }


def collect_lead_info(state: AgentState):
    name = state.get("name")
    email = state.get("email")
    platform = state.get("platform")

    if not name:
        return {
            "mode": "collecting_lead",
            "messages": state["messages"]
            + [AIMessage(content="Can I have your name?")],
        }

    if not email:
        return {
            "mode": "collecting_lead",
            "messages": state["messages"]
            + [AIMessage(content="What's your email address?")],
        }

    if not platform:
        return {
            "mode": "collecting_lead",
            "messages": state["messages"]
            + [
                AIMessage(
                    content="Which platform do you create content on? (YouTube, Instagram, etc.)"
                )
            ],
        }

    return state


def execute_lead_capture(state: AgentState):
    result = mock_lead_capture(state["name"], state["email"], state["platform"])

    return {
        "mode": "end",
        "messages": state["messages"]
        + [
            ToolMessage(content=result, tool_call_id=uuid4().hex),
            AIMessage(content="Awesome! You're all set. We'll reach out to you soon")
        ],
    }


def generate_reply(state: AgentState):
    messages = state["messages"]
    intent = state.get("intent")

    if intent == "greeting":
        system_prompt = SystemMessage(content="""
            You are a friendly AI assistant for AutoStream.
            AutoStream is a SaaS product that provides automated video editing tools for content creators.

            Keep responses:
            - Warm
            - Short
            - Conversational

            Greet the user and offer help with product info.
            """)
        final_messages = [system_prompt] + messages

    elif intent == "inquiry" and state.get("retrieved_context"):
        system_prompt = SystemMessage(content=f"""
            You are an AI assistant for AutoStream.
            AutoStream is a SaaS product that provides automated video editing tools for content creators.

            Answer the user's question using ONLY the provided context.

            Rules:
            - Be accurate and concise
            - Do NOT make up information
            - If answer is not in context, say "I don't know"

            Context:
            {state['retrieved_context']}
            """)
        final_messages = [system_prompt] + messages

    else:
        system_prompt = SystemMessage(content="""
            You are an AI assistant for AutoStream.
            AutoStream is a SaaS product that provides automated video editing tools for content creators.
            Help the user with their query.
            """)
        final_messages = [system_prompt] + messages

    response = llm.invoke(final_messages)

    return {"messages": state["messages"] + [response], "retrieved_context": None}


def ended(state: AgentState):
    return {
        "mode": "end",
        "messages": state["messages"]
        + [
            AIMessage(
                content="We've already collected your data. You're all set. We'll reach out to you soon"
            )
        ],
    }
