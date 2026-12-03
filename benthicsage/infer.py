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
"""Benthic-VLBench predictions through an OpenAI-compatible vLLM server.

Every model, trained or zero-shot, gets exactly the same input: one user turn with the image first and the request
text of ``tasks/<split>/point_label.json`` or ``grouped.json``, no system prompt and no CATAMI reference. Knowing
CATAMI is part of what is tested. The request text is the training human turn, except that the two places that ask
for a "label path" without naming CATAMI ask for a "CATAMI label path" (CATAMI_WORDING); ``--training-wording``
keeps the training text, to check on val that trained models are unaffected. Images larger than
``--image-max-pixels`` are shrunk exactly as LLaMA-Factory shrinks training images, so every model sees the same
pixels.

``--prompt-variant``: ``z0`` is the request alone (the main experiment); ``z1`` / ``z2`` put the reference of
``tasks/<split>/prompts/<variant>.json`` (label space, and in z2 one text-only example per task) before the request
text, for zero-shot models only (``benthicsage.variants``).

Decoding is greedy, without thinking and without constrained decoding. Requests already in ``--out`` are skipped and
new rows are appended as they finish, so an interrupted run resumes. Each run appends its settings to
``<out>.meta.json``. Score with ``benthicsage.score`` or ``benthicsage.results``.
"""

import argparse
import base64
import hashlib
import io
import json
import math
import mimetypes
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from benthicsage import prompt as cp
from benthicsage.common import read_jsonl, write_json
from benthicsage.variants import prefix


# The only edits to the training request text: name CATAMI where a label path is asked for without it.
CATAMI_WORDING = (
    ("maps every point number to its label path,", "maps every point number to its CATAMI label path,"),
    ('"<label path>"', '"<CATAMI label path>"'),
)
TOKENS_PER_QUESTION, TOKEN_MARGIN = 512, 256  # room for 19+ boxes or a rambling zero-shot answer


def data_url(path, max_pixels):
    """The image as sent to the server: unchanged, or shrunk like LLaMA-Factory's _preprocess_image."""
    from PIL import Image

    with Image.open(path) as image:
        if image.width * image.height <= max_pixels:
            mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
            return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        factor = math.sqrt(max_pixels / (image.width * image.height))
        resized = image.resize((int(image.width * factor), int(image.height * factor))).convert("RGB")
    buffer = io.BytesIO()
    resized.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def post(url, body, timeout=600):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:  # the server's reason (e.g. a context-length 400) is in the body
        error.msg = f"{error.msg}: {error.read().decode(errors='replace')[:2000]}"
        raise


def get(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def server_info(base_url):
    root = base_url.removesuffix("/v1")
    try:
        version = get(root + "/version").get("version")
    except OSError:
        version = None
    return dict(vllm_version=version, models=get(base_url + "/models")["data"])


def request_files(tasks_dir, kind):
    """(point file, grouped file) of the requests, as ``benthicsage.score.request_files`` picks them.

    ``single`` and ``pool`` are the supplementary test requests (``benthicsage.build supplementary``).
    """
    supplementary = tasks_dir.parent.parent / "supplementary"
    return dict(
        main=(tasks_dir / "point_label.json", tasks_dir / "grouped.json"),
        single=(None, supplementary / "single.json"),
        pool=(supplementary / "point_label_pool.json", None),
    )[kind]


def load_requests(point_file, grouped_file):
    """Point requests, then grouped requests, as (request_id, record, answer budget)."""
    requests = []
    for record in json.loads(point_file.read_text(encoding="utf-8")) if point_file else []:
        budget = cp.point_answer_budget(len(record["meta"]["gold"]))
        requests.append((record["meta"]["request_id"], record, budget))
    for record in json.loads(grouped_file.read_text(encoding="utf-8")) if grouped_file else []:
        budget = len(record["meta"]["questions"]) * TOKENS_PER_QUESTION + TOKEN_MARGIN
        requests.append((record["meta"]["request_id"], record, budget))
    ids = [r[0] for r in requests]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate request ids in {point_file}, {grouped_file}")
    return requests


def user_text(record, catami_wording=True, prompt=None):
    """The request text without its image placeholder (the chat template places the image).

    ``prompt``: a z1 / z2 reference put before the request text; the wording edits apply to it too.
    """
    human = record["conversations"][0]["value"]
    if not human.startswith(cp.IMAGE_PLACEHOLDER) or human.count(cp.IMAGE_PLACEHOLDER) != 1:
        raise ValueError(f"Expected one leading image placeholder: {human[:80]!r}")
    text = human.removeprefix(cp.IMAGE_PLACEHOLDER)
    if prompt is not None:
        text = prefix(prompt, record) + text
    if catami_wording:
        for old, new in CATAMI_WORDING:
            text = text.replace(old, new)
        if "label path" in text.replace("CATAMI label path", ""):
            raise ValueError(f"A label path is asked for without naming CATAMI: {text[:120]!r}")
    return text


def messages(record, url, catami_wording=True, prompt=None):
    text = user_text(record, catami_wording, prompt)
    return [dict(role="user", content=[dict(type="image_url", image_url=dict(url=url)), dict(type="text", text=text)])]


def existing_ids(path):
    if not path.exists():
        return set()
    ids = [row["request_id"] for row in read_jsonl(path)]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate request ids in {path}")
    return set(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks-dir", required=True, help="tasks/<split> of the Benthic-VLBench build")
    parser.add_argument("--requests", default="main", choices=("main", "single", "pool"))
    parser.add_argument("--media-root", required=True, help="Root of the task image paths")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument("--mode", choices=["t", "z"], required=True, help="t: trained; z: zero-shot (recorded only)")
    parser.add_argument(
        "--training-wording", action="store_true", help="Val check: the training text, no CATAMI_WORDING"
    )
    parser.add_argument(
        "--prompt-variant", default="z0", choices=("z0", "z1", "z2"), help="z1 / z2 add the label-space reference"
    )
    parser.add_argument("--image-max-pixels", type=int, default=524288, help="Training image_max_pixels")
    parser.add_argument("--limit", type=int, help="Smoke tests: only the first N point and N grouped requests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", required=True, help="Predictions JSONL (appended)")
    args = parser.parse_args()

    tasks_dir, media_root = Path(args.tasks_dir), Path(args.media_root)
    files = [f for f in request_files(tasks_dir, args.requests) if f]
    prompt = None
    if args.prompt_variant != "z0":
        if args.mode != "z" or args.training_wording:
            raise ValueError("z1 / z2 are zero-shot settings with the CATAMI wording")
        files.append(tasks_dir / "prompts" / f"{args.prompt_variant}.json")
        prompt = json.loads(files[-1].read_text(encoding="utf-8"))
    requests = load_requests(*request_files(tasks_dir, args.requests))
    if args.limit:
        requests = [r for r in requests if r[0].startswith("point:")][: args.limit] + [
            r for r in requests if r[0].startswith("group:")
        ][: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = existing_ids(out)
    todo = [r for r in requests if r[0] not in done]

    def run(request):
        request_id, record, budget = request
        url = data_url(media_root / record["images"][0], args.image_max_pixels)
        body = dict(
            model=args.model,
            messages=messages(record, url, not args.training_wording, prompt),
            temperature=0.0,
            seed=args.seed,
            max_tokens=budget,
            chat_template_kwargs=dict(enable_thinking=False),
        )
        started = time.time()
        try:
            reply = post(args.base_url + "/chat/completions", body)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{request_id}: {error}") from error
        return dict(
            request_id=request_id,
            output=reply["choices"][0]["message"]["content"],
            finish_reason=reply["choices"][0]["finish_reason"],
            prompt_tokens=reply["usage"]["prompt_tokens"],
            completion_tokens=reply["usage"]["completion_tokens"],
            seconds=round(time.time() - started, 2),
        )

    meta = dict(
        started_at=datetime.now(UTC).isoformat(),
        args=vars(args),
        task_files_sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        requests=len(requests),
        already_done=len(requests) - len(todo),
        catami_wording=None if args.training_wording else CATAMI_WORDING,
        server=server_info(args.base_url),
    )
    started = time.time()
    rows = []
    with out.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(args.workers) as pool:
        # Rows are written as soon as they finish, so a killed job loses only requests still in flight.
        for future in as_completed([pool.submit(run, request) for request in todo]):
            row = future.result()
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            rows.append(row)
    meta.update(
        finished_at=datetime.now(UTC).isoformat(),
        new_requests=len(rows),
        seconds=round(time.time() - started, 1),
        finish_reasons={r: sum(x["finish_reason"] == r for x in rows) for r in {x["finish_reason"] for x in rows}},
    )
    meta_path = out.with_name(out.name + ".meta.json")
    history = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    write_json(meta_path, [*history, meta])
    print(json.dumps({k: v for k, v in meta.items() if k not in ("args", "server")}, indent=1))


if __name__ == "__main__":
    main()
