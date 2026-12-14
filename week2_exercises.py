import asyncio
import json
import os
from chat_backend import (
    Conversation,
    ProviderError,
    inspect_credentials,
    mock_stream_chunks,
    select_provider,
    send_message,
)


# --- 1. Commercial LLM APIs: Architecture & Key Boundary ---
def step_1_architecture_boundary() -> None:
    diagram = """
    +-------------------+       HTTPS (Session/Auth)       +------------------------+       HTTPS + API Key       +----------------------+
    |   Client (CLI /   | -------------------------------> |   Application Server   | ----------------------------> |   LLM Provider API   |
    |   Browser UI)     | <------------------------------- |   (chat_backend.py)    | <---------------------------- |  (OpenAI / Gemini)   |
    +-------------------+        Normalized JSON           +------------------------+        Raw Model Output       +----------------------+
                                                                      ^
                                                                      |
                                                       [Holds API Key in Env Var]
                                                       (Never exposed to Client)
    """
    print("=== STEP 1: COMMERCIAL LLM API BOUNDARY ===")
    print(diagram.strip())


# --- 2. OpenAI Architecture & Authentication Check ---
def step_2_auth_inspection() -> None:
    print("\n === STEP 2: CREDENTIAL INSPECTION BEFORE NETWORK CALL ===")
    # Temporarily ensure OPENAI_API_KEY is unset to demonstrate clear local error
    saved = os.environ.pop("OPENAI_API_KEY", None)
    try:
        ok, msg = inspect_credentials("openai", mode="live")
        print(f"Live mode without key -> ok={ok} | {msg}")
    finally:
        if saved is not None:
            os.environ["OPENAI_API_KEY"] = saved


# --- 3. Gemini API Integration & Strict Provider Selector ---
def step_3_provider_selector() -> None:
    print("\n=== STEP 3: STRICT PROVIDER SELECTOR ===")
    for candidate in ["gemini", "openai", "anthropic_unknown"]:
        try:
            chosen = select_provider(candidate)
            print(f"Input '{candidate}' -> Accepted: '{chosen}'")
        except ProviderError as exc:
            print(f"Input '{candidate}' -> Rejected: {exc}")


# --- 4. Sending Prompts & Handling Responses (Fixtures) ---
def step_4_prompt_fixtures() -> None:
    print("\n=== STEP 4: PROMPT & RESPONSE FIXTURES ===")
    conv = Conversation(session_id="fixture-session")
    fixtures = [
        {"name": "valid_text", "provider": "gemini", "prompt": "Summarize weekly lab safety rules.", "fail": False},
        {"name": "empty_text", "provider": "gemini", "prompt": "   ", "fail": False},
        {"name": "oversized_text", "provider": "openai", "prompt": "A" * 2500, "fail": False},
        {"name": "provider_exception", "provider": "openai", "prompt": "Hello", "fail": True},
    ]
    for fx in fixtures:
        try:
            res = send_message(fx["provider"], fx["prompt"], conv, mode="mock", simulate_failure=fx["fail"])
            print(f"[{fx['name']}] UI Output -> status={res['status']} | reply={res['reply']}")
        except (ValueError, ProviderError) as exc:
            print(f"[{fx['name']}] UI Output -> ERROR HANDLED: {exc}")


# --- 5. Chat Completions & Conversation Isolation (Max 5 Turns) ---
def step_5_conversation_isolation() -> None:
    print("\n=== STEP 5: CONVERSATION ISOLATION & 5-TURN CAP ===")
    conv_a = Conversation(session_id="user-alpha")
    conv_b = Conversation(session_id="user-beta")

    for i in range(1, 7):
        send_message("openai", f"Alpha message {i}", conv_a, mode="mock")
    send_message("gemini", "Beta private question", conv_b, mode="mock")

    print(f"Conv A ({conv_a.session_id}) count={len(conv_a.get_history())} (capped at 5): {[t['user'] for t in conv_a.get_history()]}")
    print(f"Conv B ({conv_b.session_id}) count={len(conv_b.get_history())} (isolated): {[t['user'] for t in conv_b.get_history()]}")


# --- 6. Streaming & Asynchronous Calls ---
async def step_6_async_streaming() -> None:
    print("\n=== STEP 6: ASYNC STREAMING & INTERRUPTED STREAM ===")
    # Normal 3-chunk stream
    collected = []
    async for chunk in mock_stream_chunks("Explain async generators"):
        collected.append(chunk)
    print("Combined complete stream:", "".join(collected))

    # Interrupted stream after chunk 2
    partial = []
    try:
        async for chunk in mock_stream_chunks("Explain async generators", interrupt_after=2):
            partial.append(chunk)
    except ConnectionError as exc:
        print(f"Interrupted stream handled gracefully -> partial='{''.join(partial)}' | error={exc}")


# --- 7. Function Calling & Tool Dispatcher ---
def step_7_tool_dispatcher() -> None:
    print("\n=== STEP 7: TOOL CALL DISPATCHER ===")
    allowed_tools = {
        "get_course_notice": lambda args: f"Notice fetched for topic: {args.get('topic', 'general')}"
    }
    tool_calls = [
        {"name": "get_course_notice", "arguments": {"topic": "examinations"}},
        {"name": "delete_student_database", "arguments": {}},
    ]
    for call in tool_calls:
        fn = allowed_tools.get(call["name"])
        if fn:
            print(f"Tool '{call['name']}' -> ACCEPTED: {fn(call['arguments'])}")
        else:
            print(f"Tool '{call['name']}' -> REJECTED: Unknown/unregistered tool name.")


# --- 8. Errors, Rate Limits & Cost Management ---
def step_8_error_classification() -> None:
    print("\n=== STEP 8: HTTP ERROR CLASSIFICATION & RETRY POLICY ===")
    policies = {
        401: {"action": "DO_NOT_RETRY -> FIX_CONFIGURATION", "reason": "Invalid or missing API key; operator must update environment credentials."},
        429: {"action": "RETRY_WITH_EXPONENTIAL_BACKOFF", "reason": "Rate limit or quota exceeded; respect Retry-After header."},
        503: {"action": "RETRY_TRANSIENT_THEN_SHOW_TEMPORARY_FAILURE", "reason": "Provider service temporarily unavailable; bounded retries then graceful fallback message."},
    }
    print(json.dumps(policies, indent=2))


if __name__ == "__main__":
    step_1_architecture_boundary()
    step_2_auth_inspection()
    step_3_provider_selector()
    step_4_prompt_fixtures()
    step_5_conversation_isolation()
    asyncio.run(step_6_async_streaming())
    step_7_tool_dispatcher()
    step_8_error_classification()