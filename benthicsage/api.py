# Copyright 2026 The BenthicSage Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Closed zero-shot models on Benthic-VLBench through OpenRouter.

Each request is exactly the open-model zero-shot request of ``benthicsage.infer``: one user turn, image first
(shrunk to the training pixel budget), the CATAMI wording, and for ``--prompt-variant z1`` / ``z2`` the same
label-space reference before the request text. Point and grouped requests (one image, several questions) both go
as one call. Differences from the open models, recorded in ``<out>.meta.json``: the model reasons at
``reasoning_effort`` (``reasoning_tokens`` are added to the answer budget, as max_tokens includes them), and only
the sampling parameters the endpoint supports are sent (``params``; Sonnet takes no seed or temperature).

The provider is pinned without fallback and every sent parameter must be supported, else the call fails.

Nothing paid for is lost: each answer is appended and fsynced to ``<out>`` as soon as it arrives, and every API reply, read or not, to ``<out>.raw.jsonl``; failed attempts go to
``<out>.errors.jsonl``. Rerunning the same command skips the requests already in ``<out>``. Before sending, the key's
remaining credit is read (``GET /key``) and new spending stops ``--credit-margin`` USD before it; ``--max-cost``
caps the summed returned cost of the file. Both can be passed by at most the requests in flight. 401 / 402 / 403
(bad key, out of credit) stop the run at once; 429 waits for ``Retry-After`` (else 10, 20, 40 ... s, at most 300 s)
and 5xx and timeouts are retried, up to 6 attempts; an answer is never made up. A timed-out request may still have
been billed upstream; it is logged and sent again. ``<out>.meta.json`` gets the run's record when it starts and its
outcome (``status``: finished, stopped, budget_reached, credit_margin_reached, interrupted) when it ends, with the
key's usage before and after.

Cost estimate first: ``--sample 100`` answers a fixed random 100 requests with the same point / grouped share as
the split; ``--estimate`` then extrapolates the full run from the rows written (mean cost per kind x requests of
that kind). The sample rows stay in the output and are not paid for again in the full run.

    export OPENROUTER_API_KEY=...
    python -m benthicsage.api --model-config configs/api/gpt62_sol.yaml --prompt-variant z2 --sample 100 --max-cost 10
    python -m benthicsage.api --model-config configs/api/gpt62_sol.yaml --prompt-variant z2 --estimate

Writes ``predictions/<z|z1|z2>-vlb_<key>/<split>.jsonl`` (rows as ``benthicsage.infer`` plus usage and cost); score
with ``benthicsage.results``.
"""

import argparse
import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path

import yaml

from benthicsage import infer as vi
from benthicsage.common import load_config, read_jsonl, write_json
from benthicsage.infer import data_url


SAMPLE_SEED = 20261127
SYSTEM_PREFIX = dict(z0="z", z1="z1", z2="z2")


def system_name(model, variant):
    return f"{SYSTEM_PREFIX[variant]}-vlb_{model['key']}"


def kind(request_id):
    return request_id.split(":", 1)[0]  # point / group


def sample(requests, n, seed=SAMPLE_SEED):
    """A fixed random n requests with the split's point / grouped share (largest remainder)."""
    by_kind = {}
    for request in requests:
        by_kind.setdefault(kind(request[0]), []).append(request)
    quota = {k: n * len(v) / len(requests) for k, v in by_kind.items()}
    counts = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: counts[k] - quota[k])[: n - sum(counts.values())]:
        counts[k] += 1
    rng = random.Random(seed)
    chosen = {r[0] for k, v in sorted(by_kind.items()) for r in rng.sample(v, min(counts[k], len(v)))}
    return [r for r in requests if r[0] in chosen]


def request_body(model, record, url, budget, prompt):
    body = dict(
        model=model["served_model_name"],
        messages=vi.messages(record, url, True, prompt),
        max_tokens=budget + model["reasoning_tokens"],
        reasoning=dict(effort=model["reasoning_effort"]),
        provider=dict(only=[model["provider_slug"]], allow_fallbacks=False, require_parameters=True),
        usage=dict(include=True),
        **model.get("params", {}),
    )
    return body


def sent_parameters(model):
    """OpenRouter parameter names this config sends besides the model and messages."""
    return {"max_tokens", "reasoning", *model.get("params", {})}


def cost(row):
    return (row.get("usage") or {}).get("cost") or 0.0


def estimate(rows, requests):
    """Full-run cost from the rows written: mean cost per kind x requests of that kind."""
    total = {}
    for k in sorted({kind(r[0]) for r in requests}):
        done = [cost(r) for r in rows if kind(r["request_id"]) == k]
        n = sum(kind(r[0]) == k for r in requests)
        mean = sum(done) / len(done) if done else None
        total[k] = dict(requests=n, sampled=len(done), mean_usd=mean, full_usd=None if mean is None else mean * n)
    known = [v["full_usd"] for v in total.values()]
    return dict(by_kind=total, full_usd=None if None in known else sum(known), spent_usd=sum(cost(r) for r in rows))


class Stop(RuntimeError):
    """A failure after which no more requests are sent (credit, key, or a request that kept failing)."""


def append_line(stream, record):
    """Write one JSON line and push it to disk, so a crash loses at most the requests still in flight."""
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def key_status(http, base_url, headers):
    """OpenRouter's view of this key (limit, usage, limit_remaining, rate_limit); None when it cannot be read."""
    try:
        response = http.get(base_url + "/key", headers=headers, timeout=60)
        return response.json().get("data") if response.status_code == 200 else None
    except (http.RequestException, ValueError):
        return None


def classify(status, code):
    """(retryable, fatal) for an HTTP status or an error code in a 200 body."""
    code = code if isinstance(code, int) else status
    if code in (401, 402, 403):  # bad key, out of credit, forbidden: stop everything
        return False, True
    if code == 429 or (isinstance(code, int) and code >= 500):
        return True, False
    return False, False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--prompt-variant", default="z0", choices=("z0", "z1", "z2"))
    parser.add_argument("--config", default=None, help="Default: configs/benchmark.yaml (dataset location)")
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--image-max-pixels", type=int, default=524288, help="Training image_max_pixels")
    parser.add_argument("--sample", type=int, help="Cost estimate: only a fixed random N requests")
    parser.add_argument("--estimate", action="store_true", help="Print the full-run cost from the rows written")
    parser.add_argument("--max-cost", type=float, help="USD budget for this output file (required to send)")
    parser.add_argument("--credit-margin", type=float, default=1.0, help="Stop this many USD before the key's limit")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", help="Default: predictions/<system>/<split>.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="Print the first request without the image")
    args = parser.parse_args()

    model = yaml.safe_load(Path(args.model_config).read_text(encoding="utf-8"))
    config = load_config(args.config) if args.config else load_config()
    media_root = config["media_root"]
    tasks_dir = config["output_dir"] / "tasks" / args.split
    files = [f for f in vi.request_files(tasks_dir, "main") if f]
    prompt = None
    if args.prompt_variant != "z0":
        files.append(tasks_dir / "prompts" / f"{args.prompt_variant}.json")
        prompt = json.loads(files[-1].read_text(encoding="utf-8"))
    requests = vi.load_requests(*vi.request_files(tasks_dir, "main"))
    default = Path("predictions") / system_name(model, args.prompt_variant) / f"{args.split}.jsonl"
    out = Path(args.out) if args.out else default
    rows = list(read_jsonl(out)) if out.exists() else []
    if args.estimate:
        print(json.dumps(dict(system=out.parent.name, **estimate(rows, requests)), indent=1))
        return
    chosen = sample(requests, args.sample) if args.sample else requests
    done = vi.existing_ids(out)
    todo = [r for r in chosen if r[0] not in done]
    if args.dry_run:
        request_id, record, budget = todo[0]
        body = request_body(model, record, "<image>", budget, prompt)
        print(request_id, json.dumps(body, indent=1, ensure_ascii=False))
        return
    if args.max_cost is None:
        raise ValueError("Give --max-cost for a paid run")

    import requests as http

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY in the command environment")
    headers = {"Authorization": f"Bearer {key}"}
    listing = http.get(model["base_url"] + "/models", timeout=60)
    listing.raise_for_status()
    entry = next(m for m in listing.json()["data"] if m["id"] == model["served_model_name"])
    unsupported = sent_parameters(model) - set(entry.get("supported_parameters") or [])
    if unsupported:
        raise ValueError(f"{model['served_model_name']} does not support {sorted(unsupported)}")
    key_before = key_status(http, model["base_url"], headers)
    remaining = (key_before or {}).get("limit_remaining")
    credit_cap = None if remaining is None else remaining - args.credit_margin  # new spending allowed by the key
    print(
        f"key: limit_remaining={remaining} usage={(key_before or {}).get('usage')}; budget ${args.max_cost}",
        flush=True,
    )
    if credit_cap is not None and credit_cap <= 0:
        raise Stop(f"Key has ${remaining} left, below the ${args.credit_margin} margin; nothing sent")

    out.parent.mkdir(parents=True, exist_ok=True)
    raw_path, errors_path = out.with_name(out.name + ".raw.jsonl"), out.with_name(out.name + ".errors.jsonl")
    log_lock = threading.Lock()
    raw_stream, errors_stream = raw_path.open("a", encoding="utf-8"), errors_path.open("a", encoding="utf-8")

    def log(stream, record):
        with log_lock:
            append_line(stream, dict(time=datetime.now(UTC).isoformat(), **record))

    def call(request):
        request_id, record, budget = request
        body = request_body(
            model, record, data_url(media_root / record["images"][0], args.image_max_pixels), budget, prompt
        )
        for attempt in range(6):
            started = time.monotonic()
            failure, retryable, fatal, wait_s, result = None, False, False, None, {}
            try:
                response = http.post(
                    model["base_url"] + "/chat/completions", headers=headers, json=body, timeout=model["timeout"]
                )
                try:
                    result = response.json()
                except ValueError:
                    result = {}
                # Everything the API returned is kept before it is read, so a paid answer is never lost.
                log(
                    raw_stream,
                    dict(
                        request_id=request_id,
                        attempt=attempt,
                        status=response.status_code,
                        body=result or response.text[:5000],
                    ),
                )
                error_body = result.get("error") if isinstance(result, dict) else None
                if response.status_code != 200 or error_body:
                    code = (error_body or {}).get("code")
                    failure = f"http_{response.status_code} code={code}: {str(error_body or response.text)[:500]}"
                    retryable, fatal = classify(response.status_code, code)
                    if response.headers.get("retry-after", "").isdigit():
                        wait_s = int(response.headers["retry-after"])
                elif not result.get("choices"):
                    failure, retryable = "missing_choices", True
            except (http.Timeout, http.ConnectionError) as error:
                # A timed-out request may still be answered and billed upstream; it is logged and sent again.
                failure, retryable = type(error).__name__, True
            if not failure:
                break
            log(
                errors_stream,
                dict(request_id=request_id, attempt=attempt, failure=failure, retryable=retryable, fatal=fatal),
            )
            if fatal:
                raise Stop(f"OpenRouter {failure} on {request_id}: stopping (credit or key)")
            if retryable and attempt < 5:
                time.sleep(min(wait_s or 10 * 2**attempt, 300))
                continue
            raise Stop(f"OpenRouter {failure} on {request_id} after {attempt + 1} attempts; resume later")
        choice, usage = result["choices"][0], result.get("usage") or {}
        return dict(
            request_id=request_id,
            output=choice["message"].get("content"),
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            seconds=round(time.monotonic() - started, 2),
            usage=usage,
            response_id=result.get("id"),
            provider=result.get("provider"),
            model=result.get("model"),
        )

    meta_path = out.with_name(out.name + ".meta.json")
    history = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    meta = dict(
        status="running",
        started_at=datetime.now(UTC).isoformat(),
        args=vars(args),
        model_config=model,
        canonical_slug=entry.get("canonical_slug"),
        pricing=entry.get("pricing"),
        key_before=key_before,
        task_files_sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        requests=len(requests),
        chosen=len(chosen),
        already_done=len(chosen) - len(todo),
        catami_wording=vi.CATAMI_WORDING,
    )
    write_json(meta_path, [*history, meta])  # written now, so an interrupted run still leaves its record
    total, new, error, status = sum(cost(r) for r in rows), [], None, "finished"
    started = time.time()

    def can_send():
        spent = sum(cost(r) for r in new)
        return total < args.max_cost and (credit_cap is None or spent < credit_cap) and error is None

    try:
        with out.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(args.workers) as pool:
            pending, queue = set(), list(todo)
            while queue or pending:
                while queue and len(pending) < args.workers and can_send():
                    pending.add(pool.submit(call, queue.pop(0)))
                if not pending:
                    break
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    try:
                        row = future.result()
                    except Stop as failure:  # the requests in flight still finish and are kept
                        error = error or failure
                        print(f"STOP: {failure}", flush=True)
                        continue
                    append_line(stream, row)
                    new.append(row)
                    total += cost(row)
                    print(f"{row['request_id']} {row['finish_reason']} total ${total:.4f}", flush=True)
                if error is not None:
                    queue.clear()
    except KeyboardInterrupt:
        status = "interrupted"
        print("Interrupted: rows already written are kept; rerun the same command to resume", flush=True)
    finally:
        raw_stream.close()
        errors_stream.close()
        if error is not None:
            status = "stopped"
        elif total >= args.max_cost:
            status = "budget_reached"
        elif credit_cap is not None and sum(cost(r) for r in new) >= credit_cap:
            status = "credit_margin_reached"
        key_after = key_status(http, model["base_url"], headers)
        meta.update(
            status=status,
            finished_at=datetime.now(UTC).isoformat(),
            new_requests=len(new),
            left=len(todo) - len(new),
            seconds=round(time.time() - started, 1),
            finish_reasons={r: sum(x["finish_reason"] == r for x in new) for r in {x["finish_reason"] for x in new}},
            new_cost_usd=sum(cost(r) for r in new),
            total_cost_usd=total,
            key_after=key_after,
            error=None if error is None else str(error),
        )
        write_json(meta_path, [*history, meta])
        print(
            json.dumps(
                {k: v for k, v in meta.items() if k not in ("args", "model_config", "task_files_sha256")}, indent=1
            )
        )
    if error is not None:
        raise error


if __name__ == "__main__":
    main()
