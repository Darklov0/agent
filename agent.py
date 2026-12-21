import argparse
import json
from typing import Callable, Dict, Iterable, Optional

import requests

from tools import ToolRegistry


class OllamaProvider:
    """Calls a local Ollama model through its local HTTP API."""

    def __init__(self, model: str = "qwen2.5:0.5b", host: str = "http://127.0.0.1:11434"):
        self.model = model
        self.host = host.rstrip("/")

    def chat(self, messages: Iterable[Dict[str, str]]) -> str:
        response = requests.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "messages": list(messages), "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"]


class TravelAgent:
    def __init__(self, provider: Callable[[Iterable[Dict[str, str]]], str], tools: ToolRegistry):
        self.provider = provider
        self.tools = tools

    def run(self, user_message: str) -> str:
        tool_descriptions = self.tools.describe()
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a travel planning assistant. Choose exactly one action per turn "
                    "and return only valid JSON. Use this schema: "
                    '{"tool":"TOOL_NAME","args":{"PARAM":"VALUE"}} '
                    "or, when no tool is needed, "
                    '{"tool":"answer","answer":"FINAL_RESPONSE"}.\n'
                    f"Available tools:\n{tool_descriptions}\n"
                    "Never invent tool names or parameters. Ask for missing required parameters "
                    "by returning the answer action."
                ),
            },
            {"role": "user", "content": user_message},
        ]

        for _ in range(3):
            raw = self.provider(messages)
            try:
                action = json.loads(raw)
            except json.JSONDecodeError:
                return "The model did not return valid JSON. Please rephrase your request."

            if not isinstance(action, dict) or "tool" not in action:
                return "The model returned an invalid action."
            if action["tool"] == "answer":
                answer = action.get("answer")
                return answer if isinstance(answer, str) else "The model returned an invalid answer."

            tool_name = action["tool"]
            args = action.get("args", {})
            if not isinstance(args, dict):
                return "The model returned invalid tool parameters."

            tool_result = self.tools.execute(tool_name, args)
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "tool",
                    "content": json.dumps(tool_result, ensure_ascii=False),
                }
            )

        return "I could not complete the request safely after three tool steps."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-based travel planning agent")
    parser.add_argument("prompt", nargs="*", help="Travel request")
    parser.add_argument("--model", default="qwen2.5:0.5b", help="Ollama model name")
    parser.add_argument("--host", default="http://127.0.0.1:11434", help="Ollama host")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    provider = OllamaProvider(args.model, args.host)
    agent = TravelAgent(provider.chat, ToolRegistry())

    if args.prompt:
        print(agent.run(" ".join(args.prompt)))
        return

    print("Travel Agent - type 'exit' to quit")
    while True:
        try:
            prompt = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.lower() in {"exit", "quit"}:
            break
        if prompt:
            print(agent.run(prompt))


if __name__ == "__main__":
    main()
