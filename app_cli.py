"""
CLI Interactive Chat Interface.

Provides a terminal-based chat loop for interacting with the Multi-Tool
AI Agent for Bangladesh.

Usage:
    python app_cli.py
"""

import sys

from src.agent import get_agent


# ── ANSI Color Codes ─────────────────────────────────────────────────────────
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"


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
  • List top 10 hospitals in Dhaka with bed capacity.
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

        print(f"\n{YELLOW}Thinking...{RESET}")

        try:
            # Stream agent response
            for step in agent.stream(
                {"messages": [{"role": "user", "content": user_input}]},
                stream_mode="values",
            ):
                last_msg = step["messages"][-1]

            # Print the final response
            response = last_msg.content
            print(f"\n{GREEN}{BOLD}Agent:{RESET} {response}\n")

        except Exception as e:
            print(f"\n{RED}Error: {e}{RESET}")
            print(f"{YELLOW}Please try rephrasing your question.{RESET}\n")


if __name__ == "__main__":
    main()
