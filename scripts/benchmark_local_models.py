"""Time a simulated alert investigation on local models served by Ollama or llama.cpp.

The scenario is a fixed, artificial fan-in case with canned tool results. It measures whether a
model can run the tool loop and fill a report schema on the available hardware, and how long that
takes. It does not measure investigation quality on real alerts.

Usage: uv run python scripts/benchmark_local_models.py MODEL [MODEL ...] [--runs N] [--think]

With --llama-server, the model is the one already loaded by a running llama.cpp server, MODEL is
only a label, and the context size is the one the server was started with.
"""

import argparse
import json
import statistics
import time
import urllib.request
from collections.abc import Callable

# The IPv4 address avoids a two-second IPv6 connection timeout per request on Windows.
OLLAMA_URL = "http://127.0.0.1:11434"
LLAMA_SERVER_URL = "http://127.0.0.1:8080"
MAX_TOOL_ROUNDS = 8
ACCOUNT = 7003569253

SYSTEM_PROMPT = (
    "You are an anti-money-laundering analyst investigating one alert. Use the tools to gather "
    "evidence before concluding: look at the profile, the transactions and the counterparties, "
    "then check for known patterns. Base every statement on tool results. When the evidence is "
    "sufficient, stop calling tools and summarise your findings."
)

REPORT_PROMPT = (
    "Write the final report as JSON. Cite between 3 and 10 transactions that support the verdict, "
    "copying each transaction_id and amount exactly from the tool results."
)

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["suspicious", "not_suspicious"]},
        "typology": {
            "type": "string",
            "enum": ["fan_in", "fan_out", "cycle", "structuring", "other", "none"],
        },
        "summary": {"type": "string"},
        "citations": {
            "type": "array",
            "minItems": 3,
            "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {
                    "transaction_id": {"type": "integer"},
                    "amount": {"type": "number"},
                    "relevance": {"type": "string"},
                },
                "required": ["transaction_id", "amount", "relevance"],
            },
        },
    },
    "required": ["verdict", "typology", "summary", "citations"],
}


def build_transactions() -> list[dict]:
    """Return 40 transactions: 12 regular payments, 27 inbound credits, 1 outbound transfer."""
    regular = [
        {
            "transaction_id": 510_000 + 137 * i,
            "date": f"2023-05-{1 + 2 * i:02d}",
            "direction": "out",
            "counterparty": 4_100_000_000 + i % 4,
            "amount": round(35.4 + 11.7 * i, 2),
            "payment_type": "Debit card",
        }
        for i in range(12)
    ]
    inbound = [
        {
            "transaction_id": 520_000 + 211 * i,
            "date": f"2023-05-{18 + i // 7:02d}",
            "direction": "in",
            "counterparty": 6_200_000_000 + 7919 * i,
            "amount": round(4_210.55 + 83.15 * (i % 9), 2),
            "payment_type": "Cross-border" if i % 3 == 0 else "ACH",
        }
        for i in range(27)
    ]
    outbound = {
        "transaction_id": 531_402,
        "date": "2023-05-24",
        "direction": "out",
        "counterparty": 8_800_123_456,
        "amount": 118_450.0,
        "payment_type": "Cross-border",
    }
    return sorted([*regular, *inbound, outbound], key=lambda t: (t["date"], t["transaction_id"]))


TRANSACTIONS = build_transactions()

TOOL_RESULTS = {
    "get_account_profile": {
        "account": ACCOUNT,
        "bank_location": "UK",
        "active_since": "2022-10-09",
        "average_monthly_inbound": 1_850.0,
        "average_monthly_outbound": 1_620.0,
    },
    "get_transactions": TRANSACTIONS,
    "get_counterparties": {
        "distinct_senders": 27,
        "new_senders_in_window": 27,
        "distinct_receivers": 5,
        "largest_receiver": {"account": 8_800_123_456, "bank_location": "UAE", "share": 0.99},
    },
    "detect_patterns": {
        "fan_in": {"detected": True, "senders": 27, "days": 4},
        "fan_out": {"detected": False},
        "cycle": {"detected": False},
        "structuring": {"detected": False},
    },
}

TOOL_DESCRIPTIONS = {
    "get_account_profile": "Return the historical activity profile of an account.",
    "get_transactions": "List the transactions of an account in the alert window.",
    "get_counterparties": "Summarise the counterparties of an account in the alert window.",
    "detect_patterns": "Run detectors for known laundering patterns on an account.",
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"account": {"type": "integer", "description": "Account number"}},
                "required": ["account"],
            },
        },
    }
    for name, description in TOOL_DESCRIPTIONS.items()
]


def request(path: str, payload: dict | None = None, base_url: str = OLLAMA_URL) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    http_request = urllib.request.Request(
        f"{base_url}{path}", data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(http_request, timeout=900) as response:
        return json.load(response)


def ollama_chat(model: str, messages: list[dict], think: bool, options: dict, **extra) -> dict:
    """Send one chat request to Ollama and return the message with its timings."""
    payload = {"model": model, "messages": messages, "stream": False, "think": think}
    response = request("/api/chat", {**payload, "options": options, **extra})
    return {
        "message": response["message"],
        "load_seconds": response.get("load_duration", 0) / 1e9,
        "prompt_seconds": response.get("prompt_eval_duration", 0) / 1e9,
        "generation_seconds": response["eval_duration"] / 1e9,
        "generated_tokens": response["eval_count"],
        "context_tokens": response.get("prompt_eval_count", 0) + response["eval_count"],
    }


def llama_server_chat(
    model: str, messages: list[dict], think: bool, options: dict, **extra
) -> dict:
    """Send one chat request to a llama.cpp server and return the message with its timings."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": options["temperature"],
        "seed": options["seed"],
        "chat_template_kwargs": {"enable_thinking": think},
    }
    if "tools" in extra:
        payload["tools"] = extra["tools"]
    if "format" in extra:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "report", "schema": extra["format"]},
        }
    response = request("/v1/chat/completions", payload, LLAMA_SERVER_URL)
    timings, usage = response["timings"], response["usage"]
    return {
        "message": response["choices"][0]["message"],
        "load_seconds": 0.0,
        "prompt_seconds": timings["prompt_ms"] / 1e3,
        "generation_seconds": timings["predicted_ms"] / 1e3,
        "generated_tokens": usage["completion_tokens"],
        "context_tokens": usage["total_tokens"],
    }


def run_tool(name: str, arguments: dict) -> tuple[dict | list, bool]:
    if name not in TOOL_RESULTS or arguments.get("account") != ACCOUNT:
        return {"error": "unknown tool or account"}, False
    return TOOL_RESULTS[name], True


def score_report(content: str) -> dict:
    try:
        report = json.loads(content)
        citations = [(c["transaction_id"], c["amount"]) for c in report["citations"]]
        verdict, typology = report["verdict"], report["typology"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return {"valid_report": False}
    known = {t["transaction_id"]: t["amount"] for t in TRANSACTIONS}
    return {
        "valid_report": True,
        "verdict": verdict,
        "typology": typology,
        "citations": len(citations),
        "exact_citations": sum(known.get(i) == amount for i, amount in citations),
    }


def investigate(chat_backend: Callable, model: str, think: bool, context: int, seed: int) -> dict:
    options = {"num_ctx": context, "temperature": 0, "seed": seed}
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Investigate account {ACCOUNT}, window 2023-05-01 to 05-30."},
    ]
    responses, tools_used, invalid_calls = [], set(), 0

    def chat(**extra) -> dict:
        response = chat_backend(model, messages, think, options, **extra)
        responses.append(response)
        messages.append(response["message"])
        return response["message"]

    start = time.perf_counter()
    for _ in range(MAX_TOOL_ROUNDS):
        calls = chat(tools=TOOLS).get("tool_calls") or []
        if not calls:
            break
        for call in calls:
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            result, valid = run_tool(name, arguments)
            tools_used.add(name)
            invalid_calls += not valid
            message = {"role": "tool", "tool_name": name, "content": json.dumps(result)}
            if "id" in call:
                message["tool_call_id"] = call["id"]
            messages.append(message)
    messages.append({"role": "user", "content": REPORT_PROMPT})
    report = chat(format=REPORT_SCHEMA)
    seconds = time.perf_counter() - start

    def total(name: str) -> float:
        return sum(r[name] for r in responses)

    return {
        "seconds": seconds,
        "load_seconds": total("load_seconds"),
        "prompt_seconds": total("prompt_seconds"),
        "generation_seconds": total("generation_seconds"),
        "tokens_per_second": total("generated_tokens") / total("generation_seconds"),
        "generated_tokens": total("generated_tokens"),
        "peak_context": max(r["context_tokens"] for r in responses),
        "tools_used": len(tools_used),
        "invalid_calls": invalid_calls,
        **score_report(report["content"]),
    }


def benchmark(chat_backend: Callable, model: str, runs: int, think: bool, context: int) -> None:
    print(f"\n{model} think={think} context={context}")
    if chat_backend is ollama_chat:
        request("/api/generate", {"model": model, "options": {"num_ctx": context}})
        loaded = next(m for m in request("/api/ps")["models"] if m["name"] == model)
        size, gpu_size = loaded["size"], loaded["size_vram"]
        print(f"  memory {size / 1e9:.1f} GB, {gpu_size / size:.0%} on GPU")
    investigate(chat_backend, model, think, context, seed=0)  # warm-up, not reported
    results = [investigate(chat_backend, model, think, context, seed) for seed in range(runs)]
    for result in results:
        print(
            "  "
            + json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in result.items()})
        )
    print(f"  median duration {statistics.median(r['seconds'] for r in results):.1f} s")
    if chat_backend is ollama_chat:
        request("/api/generate", {"model": model, "keep_alive": 0})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--context", type=int, default=16_384)
    parser.add_argument("--think", action="store_true", help="enable the model's reasoning mode")
    parser.add_argument(
        "--llama-server", action="store_true", help="use a running llama.cpp server, not Ollama"
    )
    args = parser.parse_args()
    chat_backend = llama_server_chat if args.llama_server else ollama_chat
    context = args.context
    if args.llama_server:
        settings = request("/props", base_url=LLAMA_SERVER_URL)["default_generation_settings"]
        context = settings["n_ctx"]
    for model in args.models:
        benchmark(chat_backend, model, args.runs, args.think, context)


if __name__ == "__main__":
    main()
