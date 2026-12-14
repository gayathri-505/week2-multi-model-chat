import os
import sys
import time
import asyncio
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator

SUPPORTED_PROVIDERS = {"openai", "gemini"}
MAX_HISTORY_TURNS = 5
MAX_PROMPT_CHARS = 2000

# Explicitly labelled hypothetical per-token prices (USD per 1M tokens) for offline estimation
HYPOTHETICAL_PRICING_PER_1M = {
    "openai": {"model": "gpt-4o-mini (example)", "input": 0.15, "output": 0.60},
    "gemini": {"model": "gemini-2.5-flash (example)", "input": 0.075, "output": 0.30},
}


class ProviderError(Exception):
    """Custom exception for invalid providers, configuration, or simulated upstream failures."""


@dataclass
class Conversation:
    """Isolated conversation object capped at MAX_HISTORY_TURNS turns (1 turn = user + assistant)."""
    session_id: str
    turns: list[dict[str, str]] = field(default_factory=list)

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        self.turns.append({"user": user_text, "assistant": assistant_text})
        if len(self.turns) > MAX_HISTORY_TURNS:
            self.turns = self.turns[-MAX_HISTORY_TURNS:]

    def get_history(self) -> list[dict[str, str]]:
        return list(self.turns)


def select_provider(provider_name: str) -> str:
    """Rejects unknown provider names rather than silently defaulting."""
    cleaned = (provider_name or "").strip().lower()
    if cleaned not in SUPPORTED_PROVIDERS:
        raise ProviderError(
            f"Unsupported provider '{provider_name}'. Allowed providers: {sorted(SUPPORTED_PROVIDERS)}."
        )
    return cleaned


def validate_prompt(prompt: str) -> str:
    """Rejects blank or excessively long prompts."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt validation failed: input cannot be blank or whitespace-only.")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(
            f"Prompt validation failed: length {len(prompt)} exceeds maximum {MAX_PROMPT_CHARS} characters."
        )
    return prompt.strip()


def inspect_credentials(provider: str, mode: str = "mock") -> tuple[bool, str]:
    """
    Inspects environment variables before making any network call.
    Never logs or exposes secret key values.
    """
    env_var = "OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY"
    key_present = bool(os.environ.get(env_var, "").strip())
    if mode == "live" and not key_present:
        return False, f"CONFIG_ERROR: Missing required environment variable '{env_var}' for live mode."
    return True, f"CONFIG_OK: mode={mode}, provider={provider}, key_configured={key_present}"


def estimate_usage(provider: str, prompt: str, reply: str) -> dict[str, Any]:
    """Calculates a simple usage & cost estimate using hypothetical example token rates."""
    input_tokens = max(1, len(prompt) // 4)
    output_tokens = max(1, len(reply) // 4)
    rates = HYPOTHETICAL_PRICING_PER_1M[provider]
    estimated_cost = (input_tokens / 1_000_000) * rates["input"] + (output_tokens / 1_000_000) * rates["output"]
    return {
        "pricing_note": "HYPOTHETICAL_EXAMPLE_RATES_ONLY",
        "reference_model": rates["model"],
        "est_input_tokens": input_tokens,
        "est_output_tokens": output_tokens,
        "est_cost_usd": round(estimated_cost, 8),
    }


def send_message(
    provider_name: str,
    prompt: str,
    conversation: Conversation,
    mode: str = "mock",
    simulate_failure: bool = False,
) -> dict[str, Any]:
    """
    Routes a user message through validation, credential check, and mock/live backend,
    returning a normalized response dictionary.
    """
    start = time.perf_counter()
    provider = select_provider(provider_name)
    clean_prompt = validate_prompt(prompt)

    ok, cfg_msg = inspect_credentials(provider, mode=mode)
    if not ok:
        raise ProviderError(cfg_msg)

    if simulate_failure:
        raise ProviderError(f"SIMULATED_PROVIDER_FAILURE: Upstream {provider} endpoint returned 503 Unavailable.")

    if mode == "mock":
        reply_text = (
            f"[MOCK:{provider.upper()}] Normalized response to '{clean_prompt[:60]}' "
            f"(turn {len(conversation.turns) + 1})"
        )
    else:
        # Optional Week 2 live adapter hook (only runs if explicitly enabled and key is set)
        reply_text = f"[LIVE:{provider.upper()}] Live adapter placeholder—configure SDK call with approved key."

    conversation.add_turn(clean_prompt, reply_text)
    latency_ms = round((time.perf_counter() - start) * 1000, 3)

    return {
        "status": "OK",
        "mode": mode,
        "provider": provider,
        "session_id": conversation.session_id,
        "history_turns": len(conversation.turns),
        "reply": reply_text,
        "latency_ms": latency_ms,
        "usage_estimate": estimate_usage(provider, clean_prompt, reply_text),
    }


async def mock_stream_chunks(text: str, interrupt_after: int | None = None) -> AsyncGenerator[str, None]:
    """Simulates an async generator yielding three text chunks with optional interruption."""
    chunks = [f"Chunk 1: {text[:15]}... ", "Chunk 2: processing request... ", "Chunk 3: complete."]
    for idx, chunk in enumerate(chunks, start=1):
        await asyncio.sleep(0.01)
        if interrupt_after is not None and idx > interrupt_after:
            raise ConnectionError("STREAM_INTERRUPTED: Connection dropped mid-stream.")
        yield chunk


def run_cli() -> None:
    """Interactive command-line chat loop that exits cleanly without unhandled exceptions."""
    print("=== Multi-Model AI Chat Backend (CLI) ===")
    print("Available providers: openai, gemini | Mode: mock (offline)")
    try:
        raw_provider = input("Select provider [openai/gemini]: ").strip()
        provider = select_provider(raw_provider)
    except (ProviderError, EOFError, KeyboardInterrupt) as exc:
        print(f"[EXIT] {exc}")
        return

    conv = Conversation(session_id="cli-session-1")
    print(f"Connected to '{provider}' in MOCK mode. Type 'exit' or 'quit' to leave.")

    while True:
        try:
            user_input = input("You> ")
        except (EOFError, KeyboardInterrupt):
            print("Exiting chat cleanly.")
            break

        if user_input.strip().lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            result = send_message(provider, user_input, conv, mode="mock")
            print(f"Assistant> {result['reply']}")
            print(
                f"  [status={result['status']} | turns={result['history_turns']}/{MAX_HISTORY_TURNS} "
                f"| latency={result['latency_ms']}ms | est_cost=${result['usage_estimate']['est_cost_usd']}]"
            )
        except (ValueError, ProviderError) as exc:
            print(f"  [REJECTED] {exc}")


if __name__ == "__main__":
    run_cli()
