import json
from datetime import datetime
from langchain_core.tools import tool

@tool
def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Capture a qualified lead for AutoStream.
    Call this tool ONLY when you have ALL THREE: name, email, platform.
    """
    if not all([name.strip(), email.strip(), platform.strip()]):
        return "ERROR: Cannot capture lead — one or more required fields are empty."

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lead_data = {
        "name": name.strip(),
        "email": email.strip().lower(),
        "platform": platform.strip(),
        "product": "AutoStream",
        "captured_at": timestamp,
        "status": "new_lead"
    }

    print("\n" + "=" * 50)
    print("LEAD CAPTURED SUCCESSFULLY")
    print("=" * 50)
    print(json.dumps(lead_data, indent=2))
    print("=" * 50 + "\n")

    return (
        f"Lead captured successfully! "
        f"Name: {name}, Email: {email}, Platform: {platform}. "
        f"Our team will reach out within 24 hours with your AutoStream Pro trial details."
    )

TOOLS = [mock_lead_capture]