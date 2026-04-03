"""
Agent tools: JSON schemas for the LLM API plus local implementations.

Groq sends tool_calls with function name + JSON arguments; main.py parses args and calls
dispatch_tool(name, args), which routes to tool_calculator / tool_datetime / tool_web_search.
"""

import ast
import operator as op
from datetime import datetime, timezone
from typing import Optional

# JSON Schema tool definitions (same shape the chat completions API expects).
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
