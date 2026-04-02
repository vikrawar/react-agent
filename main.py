"""
FastAPI app: one-page ReAct-style agent using Groq chat completions + native tool calling.

Data flow: browser POST /api/react with { message } -> run_react_loop() -> Groq returns
assistant (+ optional tool_calls) -> we execute tools locally -> append tool messages ->
next Groq call until the model answers with plain content (no tool_calls). Trace lists
every model turn and each tool observation for the UI.
"""

import ast
import json
import os
import operator as op
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from groq import BadRequestError, Groq
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel, Field, field_validator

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

# JSON Schema tool definitions.
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate a mathematical expression using numbers, + - * / **, parentheses, "
                "and unary +/. No variables or functions—only numeric literals."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": 'Arithmetic expression, e.g. "(2 + 3) * 4**2"',
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "server_time",
            "description": (
                "Return the current date and time on the server in ISO 8601, "
                "optionally formatted with strftime."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["local", "utc"],
                        "description": "local = server local timezone, utc = UTC.",
                    },
                    "format": {
                        "type": "string",
                        "description": "Optional strftime format string, e.g. %Y-%m-%d %H:%M:%S",
                    },
                },
                "required": ["mode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the public web via DuckDuckGo and return short snippets "
                "with titles and URLs. Use for up-to-date or niche facts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]

ALLOWED_BIN_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
}
ALLOWED_UNARY_OPS = {ast.UAdd: op.pos, ast.USub: op.neg}


def _eval_math(node: ast.AST) -> float:
    """Evaluate a restricted ast AST node to a float."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ValueError("Only numeric literals are allowed.")
    if isinstance(node, ast.BinOp):
        kind = type(node.op)
        if kind not in ALLOWED_BIN_OPS:
            raise ValueError("Operator not allowed.")
        left = _eval_math(node.left)
        right = _eval_math(node.right)
        if kind is ast.Div and right == 0:
            raise ValueError("Division by zero.")
        return float(ALLOWED_BIN_OPS[kind](left, right))
    if isinstance(node, ast.UnaryOp):
        kind = type(node.op)
        if kind not in ALLOWED_UNARY_OPS:
            raise ValueError("Unary operator not allowed.")
        return float(ALLOWED_UNARY_OPS[kind](_eval_math(node.operand)))
    raise ValueError("Expression syntax not allowed.")


def tool_calculator(expression: str) -> str:
    expression = expression.strip()
    if not expression:
        return "Error: empty expression."
    tree = ast.parse(expression, mode="eval")
    value = _eval_math(tree.body)
    # Pretty-print integers without trailing .0 when exact.
    if value == int(value):
        return str(int(value))
    return str(value)


def tool_datetime(mode: str, fmt: Optional[str]) -> str:
    if mode == "utc":
        dt = datetime.now(timezone.utc)
    elif mode == "local":
        dt = datetime.now().astimezone()
    else:
        return f"Error: mode must be 'local' or 'utc', got {mode!r}."
    if fmt:
        try:
            return dt.strftime(fmt)
        except ValueError as exc:
            return f"Error: invalid strftime format: {exc}"
    return dt.isoformat()


def tool_web_search(query: str) -> str:
    query = query.strip()
    if not query:
        return "Error: empty search query."

    from duckduckgo_search import DDGS
    from duckduckgo_search.exceptions import DuckDuckGoSearchException

    lines: list[str] = []
    with DDGS() as ddgs:
        # duckduckgo_search 8.x routes text() through Bing only, which often returns
        # no rows for automated clients. Try DDG lite/html scrapers first; on rate
        # limits or empty results, fall back to text().
        items: list[dict[str, str]] = []
        for backend in (getattr(ddgs, "_text_lite", None), getattr(ddgs, "_text_html", None)):
            if not callable(backend):
                continue
            try:
                items = backend(query, None, None, 5)
            except DuckDuckGoSearchException:
                items = []
            if items:
                break
        if not items:
            try:
                items = list(ddgs.text(query, max_results=5))
            except DuckDuckGoSearchException:
                items = []
        for item in items:
            title = item.get("title", "").strip()
            body = item.get("body", "").strip()
            href = item.get("href", "").strip()
            lines.append(f"- {title}\n  {body}\n  {href}")
    if not lines:
        return "No results found."
    return "\n".join(lines)


def dispatch_tool(name: str, args: dict) -> str:
    """
    Run a single tool by Groq function name. args is parsed JSON from function.arguments.
    Returns a string observation; errors are returned as strings starting with 'Error:'.
    """
    if name == "calculator":
        expr = args.get("expression")
        if not isinstance(expr, str):
            return "Error: 'expression' must be a string."
        try:
            return tool_calculator(expr)
        except (SyntaxError, ValueError, TypeError, ZeroDivisionError) as exc:
            return f"Error: {exc}"
    if name == "server_time":
        mode = args.get("mode")
        if mode not in ("local", "utc"):
            return "Error: 'mode' must be 'local' or 'utc'."
        fmt = args.get("format")
        if fmt is not None and not isinstance(fmt, str):
            return "Error: 'format' must be a string if provided."
        return tool_datetime(mode, fmt)
    if name == "web_search":
        q = args.get("query")
        if not isinstance(q, str):
            return "Error: 'query' must be a string."
        try:
            return tool_web_search(q)
        except Exception as exc:  # noqa: BLE001 — surface search failures to the model
            return f"Error during web search: {exc}"
    return f"Error: unknown tool {name!r}."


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


def run_react_loop(user_message: str) -> tuple[str, list[dict]]:
    """
    Manual ReAct loop: repeated chat.completions until no tool_calls on the assistant message.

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


class ReactRequest(BaseModel):
    """Browser sends the user's natural-language task or question."""

    message: str = Field(min_length=1, max_length=8000)

    @field_validator("message")
    @classmethod
    def strip_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message cannot be empty or whitespace only")
        return stripped


class ReactResponse(BaseModel):
    """Final model answer plus a chronological trace for debugging."""

    answer: str
    trace: list[dict]


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    template = jinja_env.get_template("index.html")
    html = template.render()
    return HTMLResponse(content=html)


@app.post("/api/react", response_model=ReactResponse)
def api_react(body: ReactRequest) -> ReactResponse:
    try:
        answer, trace = run_react_loop(body.message)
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
    return ReactResponse(answer=answer, trace=trace)
