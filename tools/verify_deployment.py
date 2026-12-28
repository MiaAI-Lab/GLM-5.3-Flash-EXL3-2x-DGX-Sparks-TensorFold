#!/usr/bin/env python3
"""Check greedy drafting, prefix reuse and four concurrent clients. Print one JSON report."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request

sys.dont_write_bytecode = True
from client import API_URL, open_url  # noqa: E402


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(API_URL + path, data=data, headers={"Content-Type": "application/json"})
    with open_url(req, 900) as response:
        return json.load(response)


def health():
    state = request("/health")
    if not state.get("ok"):
        sys.exit("The server reported unhealthy")
    return {key: state.get(key) for key in ("streams", "pool_tokens", "context_length", "kept_prompts")}


def main():
    report = {"passed": False, "requests": []}
    records = report["requests"]

    def completion(label, messages, draft=True):
        start = time.monotonic()
        reply = request("/v1/chat/completions", {
            "model": model, "messages": messages, "max_tokens": 128, "temperature": 0, "draft": draft,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        choice = reply["choices"][0]
        content = choice["message"].get("content")
        if not content or not content.strip():
            sys.exit(f"{label} returned an empty reply")
        usage = reply.get("usage") or {}
        return {"label": label, "elapsed_s": round(time.monotonic() - start, 3),
                "finish_reason": choice["finish_reason"], "content": content,
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")}

    def concurrent(i):
        prompt = (f"Write a Python function named clamp_{i} that clamps a number to an inclusive lower and upper "
                  "bound. Include a short explanation.")
        return completion(f"concurrent-{i}", [{"role": "user", "content": prompt}])

    try:
        report["before"] = health()
        model = request("/v1/models")["data"][0]["id"]
        short = [{"role": "user", "content": "Compute 17 * 19. Reply only with the integer."}]
        for draft in (False, True):
            records.append(completion(f"draft={draft}", short, draft))
        if records[0]["content"].strip() != "323" or records[0]["content"] != records[1]["content"]:
            sys.exit("Expected identical plain and drafted answers of 323")

        system = "\n".join(f"Record {i}: amber birch cedar delta elm fir ginkgo hazel." for i in range(1200))
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": "What word follows cedar in record 1199? Reply with one word."}]
        first = completion("initial-prefix", messages)
        records.append(first)
        if first["content"].strip().lower().rstrip(".!") != "delta":
            sys.exit("Expected delta in the initial reply")
        messages.extend([{"role": "assistant", "content": first["content"]},
                         {"role": "user", "content": "What word follows elm in record 1198? Reply with one word."}])
        turn = completion("continued-prefix", messages)
        records.append(turn)
        if turn["content"].strip().lower().rstrip(".!") != "fir":
            sys.exit("Expected fir in the continuation")
        if (turn["cached_tokens"] or 0) <= 0:
            sys.exit("No cached prompt tokens reported for the continuation")

        with ThreadPoolExecutor(max_workers=4) as pool:
            records.extend(pool.map(concurrent, range(4)))
        report["after"] = health()
        report["passed"] = True
    finally:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
