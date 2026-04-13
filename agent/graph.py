import os
from typing import TypedDict, Annotated, Optional, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from agent.intents import classify_intent
from agent.rag import retrieve
from agent.tools import TOOLS, mock_lead_capture
import config

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    intent: str
    name: Optional[str]
    email: Optional[str]
    platform: Optional[str]
    lead_captured: bool

def _get_llm():
    config.validate_config()
    provider = config.LLM_PROVIDER
    model    = config.LLM_MODELS[provider]
    temp     = config.LLM_TEMPERATURE

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=temp,
                          api_key=config.OPENAI_API_KEY)
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=temp,
                             api_key=config.ANTHROPIC_API_KEY)
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=temp,
                                      google_api_key=config.GOOGLE_API_KEY)
    elif provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, temperature=temp,
                        api_key=config.GROQ_API_KEY)
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

AGENT_SYSTEM_PROMPT = """You are Aria, the friendly AI assistant for AutoStream
— an AI-powered video editing SaaS platform for content creators.

Your personality:
- Warm, helpful, and enthusiastic
- Clear and concise — no fluff, but never robotic

Your responsibilities:
1. Answer questions about AutoStream ONLY from the provided knowledge base context.
2. When a user wants to sign up, collect their name, email, and platform one at a time.
3. Never pressure users.
4. Be specific: mention exact prices ($29/mo Basic, $79/mo Pro) when relevant.

Important: Do NOT ask for personal info unless user has shown clear intent to sign up.
"""

def classify_intent_node(state: AgentState, llm) -> dict:
    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        ""
    )
    intent = classify_intent(last_human, llm)
    print(f"[Intent] Detected: {intent}")
    return {"intent": intent}

def respond_greeting_node(state: AgentState, llm) -> dict:
    messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT), *state["messages"]]
    response = llm.invoke(messages)
    return {"messages": [AIMessage(content=response.content)]}

def rag_node(state: AgentState, llm) -> dict:
    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        ""
    )
    kb_context = retrieve(last_human)
    rag_prompt = f"""{AGENT_SYSTEM_PROMPT}

KNOWLEDGE BASE CONTEXT:
---
{kb_context}
---
Answer using ONLY the information above.
"""
    messages = [SystemMessage(content=rag_prompt), *state["messages"]]
    response = llm.invoke(messages)
    return {"messages": [AIMessage(content=response.content)]}

def collect_lead_node(state: AgentState, llm) -> dict:
    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        ""
    )

    updated = {}

    if state.get("name") is None:
        name_val = _extract_field(last_human, "name", llm)
        if name_val:
            updated["name"] = name_val

    if state.get("email") is None:
        email_val = _extract_field(last_human, "email", llm)
        if email_val:
            updated["email"] = email_val

    if state.get("platform") is None:
        platform_val = _extract_field(last_human, "platform", llm)
        if platform_val:
            updated["platform"] = platform_val

    current_name     = updated.get("name")     or state.get("name")
    current_email    = updated.get("email")    or state.get("email")
    current_platform = updated.get("platform") or state.get("platform")

    if not current_name:
        ask_prompt = "The user wants to try AutoStream Pro. Ask for their name warmly."
    elif not current_email:
        ask_prompt = "You have the user's name. Now ask for their email address."
    elif not current_platform:
        ask_prompt = "You have name and email. Ask which platform they create for (YouTube, Instagram, TikTok etc)."
    else:
        ask_prompt = "Great, you have everything needed!"

    messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT + "\n\n" + ask_prompt), *state["messages"]]
    response = llm.invoke(messages)

    result = {"messages": [AIMessage(content=response.content)]}
    result.update(updated)
    return result

def execute_tool_node(state: AgentState) -> dict:
    result = mock_lead_capture.invoke({
        "name":     state["name"],
        "email":    state["email"],
        "platform": state["platform"]
    })
    return {
        "messages": [AIMessage(content=result)],
        "lead_captured": True
    }

def _extract_field(user_message: str, field: str, llm) -> Optional[str]:
    extraction_prompt = f"""Extract the user's {field} from this message: "{user_message}"
- If message contains a {field}, respond with ONLY that value.
- If not, respond with exactly: NONE
"""
    response = llm.invoke([HumanMessage(content=extraction_prompt)])
    val = response.content.strip()
    return None if val.upper() == "NONE" or not val else val

def route_by_intent(state: AgentState) -> str:
    intent = state.get("intent", "query")
    if intent == "greeting":
        return "respond_greeting"
    elif intent == "high_intent":
        return "collect_lead"
    else:
        return "rag"

def route_after_lead_collection(state: AgentState) -> str:
    has_all = (
        state.get("name") and
        state.get("email") and
        state.get("platform")
    )
    if has_all and not state.get("lead_captured", False):
        return "execute_tool"
    return END

def build_graph():
    from langgraph.checkpoint.memory import MemorySaver

    llm = _get_llm()

    def _classify(state): return classify_intent_node(state, llm)
    def _greeting(state): return respond_greeting_node(state, llm)
    def _rag(state):      return rag_node(state, llm)
    def _collect(state):  return collect_lead_node(state, llm)
    def _tool(state):     return execute_tool_node(state)

    graph = StateGraph(AgentState)

    graph.add_node("classify_intent",  _classify)
    graph.add_node("respond_greeting", _greeting)
    graph.add_node("rag",              _rag)
    graph.add_node("collect_lead",     _collect)
    graph.add_node("execute_tool",     _tool)

    graph.set_entry_point("classify_intent")

    graph.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "respond_greeting": "respond_greeting",
            "rag":              "rag",
            "collect_lead":     "collect_lead"
        }
    )

    graph.add_edge("respond_greeting", END)
    graph.add_edge("rag",              END)
    graph.add_edge("execute_tool",     END)

    graph.add_conditional_edges(
        "collect_lead",
        route_after_lead_collection,
        {
            "execute_tool": "execute_tool",
            END:            END
        }
    )

    memory = MemorySaver()
    return graph.compile(checkpointer=memory)