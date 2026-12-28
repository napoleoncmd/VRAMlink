import concurrent.futures
import json
import sys
import time
import urllib.request

from vramlink import MODEL_ALIAS


def request(body, endpoint="completion"):
    req = urllib.request.Request(
        "http://127.0.0.1:8080/" + endpoint,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=180)


def run(topic):
    start = time.monotonic()
    prompt = f"Write Python code for a complete {topic} implementation with extensive tests and comments.\n```python\n"
    if topic == "1100":
        prompt = "".join(f"def value_{i}(): return {i}\n" for i in range(1100)) + prompt
    first = None
    with request(dict(prompt=prompt, n_predict=256, temperature=0, ignore_eos=True,
                      stream=True, cache_prompt=False)) as response:
        for line in response:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            item = json.loads(line[6:])
            if item.get("content") and first is None:
                first = time.monotonic() - start
            if item.get("stop"):
                return dict(topic=topic, ttft=first, timings=item["timings"])
    raise RuntimeError("incomplete stream")


def main():
    if "--context" in sys.argv:
        print(json.dumps(run("1100")))
        return

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for topics in [["binary heap"], ["LRU cache"], ["trie"], ["graph traversal", "merge sort"]]:
            start = time.monotonic()
            results = list(pool.map(run, topics))
            elapsed = time.monotonic() - start
            print(json.dumps(dict(
                results=results,
                wall_seconds=elapsed,
                aggregate_tps=sum(x["timings"]["predicted_n"] for x in results) / elapsed,
            )), flush=True)
    if "--speed" in sys.argv:
        return

    tool = dict(type="function", function=dict(
        name="read_file",
        description="Read a file",
        parameters=dict(type="object", properties=dict(path=dict(type="string")), required=["path"]),
    ))
    for path in ["README.md", "src/vramlink/dashboard.py", "tests/test_registry.py"]:
        body = dict(
            model=MODEL_ALIAS,
            messages=[dict(role="user", content=f"Use read_file to read {path} now.")],
            tools=[tool], temperature=0, max_tokens=128,
        )
        msg = json.load(request(body, "v1/chat/completions"))["choices"][0]["message"]
        print(json.dumps(dict(expected=path, message=msg)), flush=True)


if __name__ == "__main__":
    main()
