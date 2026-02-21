"""
CLI Interactive Chat Interface.

Provides a terminal-based chat loop for interacting with the Multi-Tool
AI Agent for Bangladesh.

Usage:
    python app_cli.py
"""

import sys

from langchain_core.messages import AIMessage, ToolMessage

from src.agent import get_agent


# ── ANSI Color Codes ─────────────────────────────────────────────────────────
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
BLUE = "\033[94m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

TOOL_COLORS = {
    "query_institutions": BLUE,
    "query_hospitals": RED,
    "query_restaurants": YELLOW,
    "web_search": GREEN,
}

TOOL_LABELS = {
    "query_institutions": "📚 Institutions DB",
    "query_hospitals": "🏥 Hospitals DB",
    "query_restaurants": "🍽️  Restaurants DB",
    "web_search": "🌐 Web Search",
}


def print_banner():
    """Print the application banner."""
    print(f"""
{CYAN}{BOLD}╔══════════════════════════════════════════════════════════════╗
║        Multi-Tool AI Agent for Bangladesh 🇧🇩              ║
║                                                              ║
║  Ask questions about:                                        ║
║    📚 Institutions (universities, colleges, schools)         ║
║    🏥 Hospitals (clinics, health facilities)                 ║
║    🍽️  Restaurants (ratings, locations, cuisine)             ║
║    🌐 General Knowledge (policies, culture, history)         ║
║                                                              ║
║  Type 'quit' or 'exit' to stop.                              ║
╚══════════════════════════════════════════════════════════════╝{RESET}
""")


def print_examples():
    """Print example queries."""
    print(f"""{YELLOW}Example queries:{RESET}
  • List top 10 hospitals in Dhaka.
  • Which universities in Bangladesh offer medical degrees?
  • Find restaurants in Chattogram serving biryani.
  • What is the healthcare policy of Bangladesh?
  • How many government institutions are in Rajshahi?
""")


def main():
    """Run the interactive CLI chat loop."""
    print_banner()
    print_examples()

    try:
        agent = get_agent()
    except Exception as e:
        print(f"{RED}Error initializing agent: {e}{RESET}")
        print(f"{YELLOW}Make sure you have set GOOGLE_API_KEY in your .env file.{RESET}")
        sys.exit(1)

    print(f"{GREEN}Agent ready! Start asking questions.{RESET}\n")

    while True:
        try:
            user_input = input(f"{BOLD}{CYAN}You: {RESET}").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{YELLOW}Goodbye!{RESET}")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print(f"{YELLOW}Goodbye!{RESET}")
            break

        print()
        final_response = ""

        try:
            for chunk in agent.stream(
                {"messages": [{"role": "user", "content": user_input}]},
                stream_mode="updates",
            ):
                for step, data in chunk.items():
                    msg = data["messages"][-1]

                    # ── Model calling a tool ──────────────────────────────────
                    if (
                        step == "model"
                        and isinstance(msg, AIMessage)
                        and msg.tool_calls
                    ):
                        for tc in msg.tool_calls:
                            color = TOOL_COLORS.get(tc["name"], MAGENTA)
                            label = TOOL_LABELS.get(tc["name"], tc["name"])
                            query_arg = tc.get("args", {}).get("query", "")
                            print(
                                f"  {color}{BOLD}→ Tool: {label}{RESET}  "
                                f"{DIM}query: \"{query_arg}\"{RESET}"
                            )

                    # ── Tool returned a result ────────────────────────────────
                    elif step == "tools" and isinstance(msg, ToolMessage):
                        label = TOOL_LABELS.get(msg.name, msg.name)
                        print(f"  {DIM}✓ {label} responded{RESET}")

                    # ── Final model response ──────────────────────────────────
                    elif (
                        step == "model"
                        and isinstance(msg, AIMessage)
                        and not msg.tool_calls
                        and msg.content
                    ):
                        final_response = msg.content

            print(f"\n{GREEN}{BOLD}Agent:{RESET} {final_response}\n")

        except Exception as e:
            print(f"\n{RED}Error: {e}{RESET}")
            print(f"{YELLOW}Please try rephrasing your question.{RESET}\n")


if __name__ == "__main__":
    main()
