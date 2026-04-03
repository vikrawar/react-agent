"""
FastAPI app: one-page ReAct-style agent using Groq chat completions + native tool calling.

Data flow: browser POST /api/react with { message } -> run_react_loop() -> Groq returns
assistant (+ optional tool_calls) -> we execute tools locally -> append tool messages ->
next Groq call until the model answers with plain content (no tool_calls). Trace lists
every model turn and each tool observation for the UI.
"""

import json
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from groq import BadRequestError, Groq
from jinja2 import Environment, FileSystemLoader, select_autoescape

from models import ReactRequest, ReactResponse
from tools import TOOL_DEFINITIONS, dispatch_tool

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
MAX_REACT_STEPS = int(os.environ.get("MAX_REACT_STEPS", "5"))

SYSTEM_PROMPT = """You are a careful assistant that uses tools when they add facts or computation you cannot do reliably yourself.

Tool calling (critical): The chat API supplies tools natively. When you need a tool, you MUST invoke it only through that mechanism—never simulate tools in text. Do not output XML, HTML, angle brackets, or strings like <function=...>, Reason/Act/Observation blocks, or pseudo-JSON meant to stand in for a call. Do not prefix tool names with "function=" in plain text. Invalid pseudo-calls cause hard failures.

Reasoning: Before calling tools, briefly say in normal prose what you know, what is missing, and what you will do next—unless you can answer immediately without tools.

Using tools: Call the registered functions (calculator, server_time, web_search) with arguments that strictly match each tool's schema—valid JSON objects only (e.g. server_time requires "mode": "local" or "utc"). One logical need → one tool call is fine; parallel calls are allowed when lookups are independent.

After each tool result, use it in your reasoning. Do not invent tool outputs.

Final answer: When you have enough information, reply in clear natural language only, with no tool calls that turn.

If no tool applies, answer directly.

Tools: calculator (numeric math), server_time (server local or UTC ISO time; optional strftime format), web_search (DuckDuckGo snippets—note when results are thin).
"""


def _groq_chat_completion(
    client: Groq,
    *,
    model: str,
    messages: list[dict],
    tools: list[dict],
) -> object:
    """
    Request a chat completion with tools. On Groq tool_use_failed (model emitted
    pseudo-tool text instead of native tool_calls), retry with stricter system
    nudges and temperature 0. parallel_tool_calls=False reduces flaky formatting
    on some Llama builds.
    """
    retry_suffixes = [
        (
            "\n\nRetry: Groq rejected the last turn (tool_use_failed). Use only native "
            "function/tool_calls—never <function=name{...}>, XML, or pseudo-calls in prose."
        ),
        (
            "\n\nSecond retry: if you need server time or math, call the tool via the API; "
            "do not type tool names or JSON inside angle brackets."
        ),
    ]
    extra_system = ""
    last_exc: Optional[BadRequestError] = None
    for attempt in range(1 + len(retry_suffixes)):
        patched = list(messages)
        if extra_system and patched and patched[0].get("role") == "system":
            sys_msg = patched[0]
            patched = [
                {**sys_msg, "content": (sys_msg.get("content") or "") + extra_system},
                *patched[1:],
            ]
        kwargs: dict = {
            "model": model,
            "messages": patched,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "temperature": 0.2 if attempt == 0 else 0.0,
        }
        try:
            return client.chat.completions.create(**kwargs)
        except BadRequestError as exc:
            last_exc = exc
            body = exc.body
            code = None
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict):
                    code = err.get("code")
            if code != "tool_use_failed":
                raise
            if attempt >= len(retry_suffixes):
                raise
            extra_system += retry_suffixes[attempt]
    raise last_exc  # pragma: no cover


def assistant_message_to_dict(msg) -> dict:
    """Build an assistant chat message dict for the next Groq request (preserves tool_calls)."""
    out: dict = {
        "role": "assistant",
        # Empty string when the model only emits tool_calls (some stacks reject null).
        "content": msg.content or "",
    }
    if msg.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                },
            }
            for tc in msg.tool_calls
        ]
    return out


def run_react_loop(
    user_message: str, history: list[dict]
) -> tuple[str, list[dict]]:
    """
    Manual ReAct loop: repeated chat.completions until no tool_calls on the assistant message.

    history: prior [{"role": "user/assistant", "content": ...}] turns prepended after system
    prompt so the model has conversational context from previous exchanges.

    Trace entries use phase 'model' (assistant content + tool_calls summary) or 'tool'
    (one row per tool invocation with observation).
    """
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Server missing GROQ_API_KEY. Set it in the environment or .env file.",
        )

    client = Groq(api_key=GROQ_API_KEY)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": user_message},
    ]
    trace: list[dict] = []

    for step in range(MAX_REACT_STEPS):
        completion = _groq_chat_completion(
            client,
            model=GROQ_MODEL,
            messages=messages,
            tools=TOOL_DEFINITIONS,
        )
        msg = completion.choices[0].message
        tool_calls_payload = None
        if msg.tool_calls:
            tool_calls_payload = [
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }
                for tc in msg.tool_calls
            ]
        trace.append(
            {
                "step": step,
                "phase": "model",
                "assistant_content": msg.content,
                "tool_calls": tool_calls_payload,
            }
        )

        if not msg.tool_calls:
            final = (msg.content or "").strip()
            if not final:
                final = "(No text returned; check trace for tool-only turns.)"
            return final, trace

        messages.append(assistant_message_to_dict(msg))

        for tc in msg.tool_calls:
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    raise TypeError("arguments JSON must be an object")
            except (json.JSONDecodeError, TypeError) as exc:
                observation = f"Error: could not parse tool arguments as JSON object: {exc}"
                args_repr = raw_args
            else:
                args_repr = json.dumps(args)
                observation = dispatch_tool(name, args)

            trace.append(
                {
                    "step": step,
                    "phase": "tool",
                    "tool_call_id": tc.id,
                    "tool_name": name,
                    "arguments": args_repr,
                    "observation": observation,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": name,
                    "content": observation,
                }
            )

    last = trace[-1] if trace else {}
    partial = ""
    if last.get("phase") == "model":
        partial = (last.get("assistant_content") or "").strip()
    return (
        partial or f"Stopped after {MAX_REACT_STEPS} model steps without a final answer.",
        trace,
    )


# --- FastAPI ---

# In-memory conversation history: list of {"role": "user"/"assistant", "content": ...} dicts.
# Shared across all browser sessions (single-user demo); reset via DELETE /api/history.
conversation_history: list[dict] = []

app = FastAPI(title="Groq ReAct Agent")
app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static",
)

jinja_env = Environment(
    loader=FileSystemLoader(BASE_DIR / "templates"),
    autoescape=select_autoescape(["html", "xml"]),
)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    template = jinja_env.get_template("index.html")
    html = template.render()
    return HTMLResponse(content=html)


@app.delete("/api/history", status_code=204)
def clear_history() -> None:
    """Reset conversation memory (browser 'Clear' button calls this)."""
    global conversation_history
    conversation_history = []


@app.post("/api/react", response_model=ReactResponse)
def api_react(body: ReactRequest) -> ReactResponse:
    global conversation_history
    try:
        answer, trace = run_react_loop(body.message, conversation_history)
    except BadRequestError as exc:
        # Groq tool_use_failed: model printed pseudo tool syntax; retries already tried.
        detail = getattr(exc, "message", str(exc))
        raise HTTPException(
            status_code=502,
            detail=(
                "Groq could not complete tool calling for this model turn. "
                "Try setting GROQ_MODEL to a tool-oriented model from "
                "https://console.groq.com/docs/models — or rephrase the question. "
                f"Provider detail: {detail}"
            ),
        ) from exc
    conversation_history.append({"role": "user", "content": body.message})
    conversation_history.append({"role": "assistant", "content": answer})
    return ReactResponse(answer=answer, trace=trace)
