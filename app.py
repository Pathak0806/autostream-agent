import os
import sys
import uuid
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from agent.graph import build_graph

def check_environment():
    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("\nOPENAI_API_KEY not found.")
        print("Please set it in your .env file.")
        sys.exit(1)
    print("API key loaded successfully.\n")

BANNER = """
╔══════════════════════════════════════════════════════╗
║   AutoStream AI Agent  —  Social-to-Lead Workflow    ║
║   Type 'quit' or 'exit' to end the session           ║
╚══════════════════════════════════════════════════════╝
"""

def run_conversation():
    check_environment()
    print(BANNER)

    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print("  Session started. Say hello to Aria!\n")
    print("  " + "-" * 54)

    while True:
        try:
            user_input = input("\n  You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Session ended. Goodbye!\n")
            break

        if user_input.lower() in ("quit", "exit", "bye", "q"):
            print("\n  Aria: Thanks for chatting! Good luck with your content.\n")
            break

        if not user_input:
            continue

        try:
            result = graph.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=config
            )

            messages = result.get("messages", [])
            ai_messages = [m for m in messages if hasattr(m, "content") and not isinstance(m, HumanMessage)]

            if ai_messages:
                print(f"\n  Aria: {ai_messages[-1].content}\n")
                print("  " + "-" * 54)

            if result.get("lead_captured"):
                print("  Lead capture complete! Session done.\n")
                break

        except Exception as e:
            print(f"\n  Error: {e}")
            print("  Please check your API key and try again.\n")

if __name__ == "__main__":
    run_conversation()