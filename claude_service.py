import os


DEFAULT_MODEL = "claude-haiku-4-5"


def ask_claude(message, history=None, api_key=None, model=None):
    api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return "Claude API key is not configured."

    try:
        from anthropic import Anthropic
    except ImportError:
        return "The Anthropic package is not installed."

    try:
        client = Anthropic(api_key=api_key)
        messages = []

        for entry in history or []:
            role = entry.get("role")
            content = entry.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": message})

        response = client.messages.create(
            model=model or os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL),
            max_tokens=int(os.getenv("ANTHROPIC_MAX_TOKENS", "500")),
            system=(
                "You are Tommy, a helpful desktop assistant. "
                "Answer clearly and concisely. Do not claim to perform actions "
                "that the user has not asked you to perform."
            ),
            messages=messages,
        )

        text = "".join(
            block.text
            for block in getattr(response, "content", [])
            if getattr(block, "type", None) == "text" and getattr(block, "text", None)
        )
        return text.strip() or "Claude returned an empty response."
    except Exception as error:
        return f"Claude API error: {error}"
