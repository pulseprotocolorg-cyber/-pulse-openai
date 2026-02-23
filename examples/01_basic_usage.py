"""Basic usage of PULSE-OpenAI adapter.

Shows how to send PULSE messages to OpenAI and get responses.
No OpenAI boilerplate — just semantic messages.

Usage:
    export OPENAI_API_KEY="sk-your-key"
    python examples/01_basic_usage.py
"""

import os
from pulse import PulseMessage
from pulse_openai import OpenAIAdapter


def main():
    # Create adapter
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Set OPENAI_API_KEY environment variable to run this example.")
        print("Showing what the code looks like:\n")
        show_demo()
        return

    adapter = OpenAIAdapter(api_key=api_key)
    adapter.connect()

    # --- Query ---
    print("=== Query ===")
    query = PulseMessage(
        action="ACT.QUERY.DATA",
        parameters={"query": "What is a semantic protocol? Answer in 2 sentences."},
    )
    response = adapter.send(query)
    print(f"Answer: {response.content['parameters']['result']}")
    print(f"Tokens: {response.content['parameters']['usage']['total_tokens']}")

    # --- Sentiment Analysis ---
    print("\n=== Sentiment Analysis ===")
    sentiment = PulseMessage(
        action="ACT.ANALYZE.SENTIMENT",
        parameters={"text": "I absolutely love how clean this API is!"},
    )
    response = adapter.send(sentiment)
    print(f"Result: {response.content['parameters']['result']}")

    # --- Text Generation ---
    print("\n=== Text Generation ===")
    create = PulseMessage(
        action="ACT.CREATE.TEXT",
        parameters={
            "instructions": "Write a haiku about AI communication protocols",
            "temperature": 0.9,
        },
    )
    response = adapter.send(create)
    print(f"Generated:\n{response.content['parameters']['result']}")

    # --- Translation ---
    print("\n=== Translation ===")
    translate = PulseMessage(
        action="ACT.TRANSFORM.TRANSLATE",
        parameters={
            "text": "PULSE Protocol enables universal AI communication.",
            "target_language": "Japanese",
        },
    )
    response = adapter.send(translate)
    print(f"Translation: {response.content['parameters']['result']}")

    # --- Health Check ---
    print("\n=== Adapter Health ===")
    status = adapter.health_check()
    print(f"Requests: {status['requests']}, Errors: {status['errors']}")

    adapter.disconnect()
    print("\nDone!")


def show_demo():
    """Show code without running API calls."""
    print("""
    from pulse import PulseMessage
    from pulse_openai import OpenAIAdapter

    adapter = OpenAIAdapter(api_key="sk-...")
    adapter.connect()

    # Ask a question — one message, one response
    msg = PulseMessage(
        action="ACT.QUERY.DATA",
        parameters={"query": "What is PULSE Protocol?"}
    )
    response = adapter.send(msg)
    print(response.content["parameters"]["result"])

    # Analyze sentiment — same interface, different action
    msg = PulseMessage(
        action="ACT.ANALYZE.SENTIMENT",
        parameters={"text": "I love this product!"}
    )
    response = adapter.send(msg)
    print(response.content["parameters"]["result"])

    # Switch to GPT-4o for complex tasks
    msg = PulseMessage(
        action="ACT.ANALYZE.PATTERN",
        parameters={"data": "sales data...", "model": "gpt-4o"}
    )
    response = adapter.send(msg)
    """)


if __name__ == "__main__":
    main()
