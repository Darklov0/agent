import argparse
import json
import logging
from typing import Callable, Dict, Iterable

import requests

from tools import ToolRegistry

LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL = "qwen2.5:7b"


class OllamaProvider:
    """Calls a local Ollama model through its local HTTP API."""

    def __init__(self, model: str = DEFAULT_MODEL, host: str = "http://127.0.0.1:11434"):
        self.model = model
        self.host = host.rstrip("/")

    def chat(self, messages: Iterable[Dict[str, str]]) -> str:
        response = requests.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": list(messages),
                "format": "json",
                "options": {"temperature": 0},
                "stream": False,
            },
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Ollama returned an invalid response")
        message = data.get("message")
        if not isinstance(message, dict):
            raise ValueError("Ollama response did not contain a message")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ollama returned an empty response")
        return content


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
            try:
                raw = self.provider(messages)
            except requests.RequestException as exc:
                LOGGER.warning("LLM request failed: %s", exc)
                return "The language model request failed. Check that Ollama is running and try again."
            except Exception:
                LOGGER.exception("Unexpected language model provider failure")
                return "The language model could not complete the request. Please try again."

            if not isinstance(raw, str) or not raw.strip():
                return "The model returned an empty or invalid response."
            try:
                action = json.loads(raw)
            except json.JSONDecodeError:
                return (
                    "Ollama returned invalid JSON despite JSON mode being enabled. "
                    "Please retry; if it continues, try a larger model."
                )

            if not isinstance(action, dict) or not isinstance(action.get("tool"), str):
                return "The model returned an invalid action."
            if action["tool"] == "answer":
                answer = action.get("answer")
                return (
                    answer.strip()
                    if isinstance(answer, str) and answer.strip()
                    else "The model returned an invalid answer."
                )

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
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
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
