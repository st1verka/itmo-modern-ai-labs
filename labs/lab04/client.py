from statistics import mean
from time import perf_counter
import requests

url = "http://localhost:8000"
with requests.Session() as session:
    def call(prompt):
        start = perf_counter()
        r = session.post(url + "/predict", json={"prompt": prompt,
                         "max_new_tokens": 16}, timeout=30)
        elapsed = (perf_counter() - start) * 1000
        r.raise_for_status()
        return r.json(), elapsed

    print(session.get(url + "/health", timeout=10).json())
    call("ROMEO:")
    times = []
    for i, prompt in enumerate(["ROMEO:", "KING:", "I love"] * 5):
        body, ms = call(prompt)
        times.append(ms)
        if i < 3:
            print(body)
        print(f"{i+1:2}  {prompt:8}  HTTP 200  {ms:.2f} ms")
    print(f"Mean: {mean(times):.2f} ms   Min: {min(times):.2f} ms   Max: {max(times):.2f} ms")
    bad = session.post(url + "/predict", json={"prompt": ""}, timeout=10)
    assert bad.status_code == 422
    print("Empty prompt:", bad.status_code)
