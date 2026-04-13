from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel

INTENT_SYSTEM_PROMPT = """You are an intent classification engine for AutoStream,
an AI-powered video editing SaaS tool.

Your ONLY job is to classify the user's latest message into exactly ONE of these intents:

1. "greeting"    - User is saying hello, asking who you are, or making small talk.
2. "query"       - User is asking about pricing, features, plans, policies, or
                   anything factual about AutoStream.
3. "high_intent" - User clearly wants to sign up, start a trial, buy a plan,
                   or try the product.

Rules:
- Respond with ONLY the single word: greeting, query, or high_intent
- No punctuation, no explanation, no other text.
- When in doubt between query and high_intent, choose high_intent if there is
  any sign the user wants to take action.
"""

def classify_intent(user_message: str, llm: BaseChatModel) -> str:
    messages = [
        SystemMessage(content=INTENT_SYSTEM_PROMPT),
        HumanMessage(content=user_message)
    ]

    response = llm.invoke(messages)
    raw = response.content.strip().lower()

    if "high" in raw:
        return "high_intent"
    elif "greet" in raw:
        return "greeting"
    elif "query" in raw:
        return "query"
    else:
        print(f"[IntentClassifier] Unexpected response: '{raw}' — defaulting to 'query'")
        return "query"
