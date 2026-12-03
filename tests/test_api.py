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
"""Closed-model requests (benthicsage.api) match the open-model zero-shot requests; no real API call."""

import json
import os
import sys
from pathlib import Path

import pytest
import yaml

from benthicsage import api
from benthicsage import infer as vi
from benthicsage.common import load_config
from benthicsage.results import CLOSED


CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs/api").glob("*.yaml"))
needs_build = pytest.mark.skipif(not os.environ.get("BENTHIC_VLBENCH_ROOT"), reason="BENTHIC_VLBENCH_ROOT not set")


def tasks_dir():
    return load_config()["output_dir"] / "tasks" / "test"


def fake_requests(points, groups):
    return [(f"point:{i}", None, 1) for i in range(points)] + [(f"group:{i}", None, 1) for i in range(groups)]


def test_configs_are_the_closed_systems():
    keys = {yaml.safe_load(p.read_text())["key"] for p in CONFIGS}
    assert keys == set(CLOSED)
    for path in CONFIGS:
        assert path.stem == yaml.safe_load(path.read_text())["key"]


def test_system_names():
    model = dict(key="sonnet55")
    assert [api.system_name(model, v) for v in ("z0", "z1", "z2")] == [
        "z-vlb_sonnet55",
        "z1-vlb_sonnet55",
        "z2-vlb_sonnet55",
    ]


def test_sample_keeps_share_and_is_fixed():
    requests = fake_requests(746, 1420)
    chosen = api.sample(requests, 100)
    assert len(chosen) == 100
    assert sum(api.kind(r[0]) == "point" for r in chosen) == 34  # 746 / 2166 * 100 = 34.4
    assert chosen == api.sample(requests, 100)


def test_estimate_extrapolates_per_kind():
    requests = fake_requests(10, 20)
    rows = [dict(request_id="point:0", usage=dict(cost=0.01)), dict(request_id="group:0", usage=dict(cost=0.03))]
    result = api.estimate(rows, requests)
    assert result["full_usd"] == pytest.approx(10 * 0.01 + 20 * 0.03)
    assert result["spent_usd"] == pytest.approx(0.04)
    assert api.estimate(rows[:1], requests)["full_usd"] is None


@needs_build
@pytest.mark.parametrize("variant", ["z0", "z1", "z2"])
def test_messages_equal_open_source(variant):
    prompt = None if variant == "z0" else json.loads((tasks_dir() / "prompts" / f"{variant}.json").read_text())
    requests = vi.load_requests(*vi.request_files(tasks_dir(), "main"))
    for path in CONFIGS:
        model = yaml.safe_load(path.read_text())
        for _, record, budget in requests[:3] + requests[-3:]:
            body = api.request_body(model, record, "<image>", budget, prompt)
            assert body["messages"] == vi.messages(record, "<image>", True, prompt)
            assert body["max_tokens"] == budget + model["reasoning_tokens"]
            assert set(body) - {"model", "messages", "provider", "usage"} == api.sent_parameters(model)


def test_classify_stops_on_credit_and_key_errors():
    assert api.classify(402, None) == (False, True)
    assert api.classify(200, 402) == (False, True)
    assert api.classify(401, None) == (False, True)
    assert api.classify(429, None) == (True, False)
    assert api.classify(502, None) == (True, False)
    assert api.classify(400, None) == (False, False)


@needs_build
def test_run_keeps_answers_and_resumes_after_credit_runs_out(tmp_path, monkeypatch):
    """A fake OpenRouter answers 3 requests, then says the credit is gone; a rerun sends only what is left."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = dict(answers_left=3, chat_calls=0)
    lock = threading.Lock()

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.endswith("/models"):
                self.reply(
                    200,
                    dict(
                        data=[
                            dict(
                                id="fake/model",
                                canonical_slug="fake/model-1",
                                pricing={},
                                supported_parameters=["max_tokens", "reasoning", "seed"],
                            )
                        ]
                    ),
                )
            else:
                self.reply(200, dict(data=dict(limit=10, usage=0, limit_remaining=10)))

        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            with lock:
                state["chat_calls"] += 1
                ok = state["answers_left"] > 0
                state["answers_left"] -= ok
            if ok:
                self.reply(
                    200,
                    dict(
                        id="r",
                        model="fake/model-1",
                        choices=[dict(message=dict(content="{}"), finish_reason="stop")],
                        usage=dict(prompt_tokens=1, completion_tokens=1, cost=0.01),
                    ),
                )
            else:
                self.reply(402, dict(error=dict(code=402, message="Insufficient credits")))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    config = tmp_path / "fake.yaml"
    config.write_text(
        yaml.safe_dump(
            dict(
                key="fake",
                base_url=f"http://127.0.0.1:{server.server_port}",
                served_model_name="fake/model",
                provider_slug="fake",
                reasoning_effort="low",
                reasoning_tokens=16,
                params=dict(seed=42),
                timeout=30,
            )
        )
    )
    out = tmp_path / "test.jsonl"
    argv = [
        "api",
        "--model-config",
        str(config),
        "--sample",
        "8",
        "--max-cost",
        "5",
        "--workers",
        "1",
        "--out",
        str(out),
    ]
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(api.Stop):
        api.main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 3
    meta = json.loads(out.with_name("test.jsonl.meta.json").read_text())
    assert meta[-1]["status"] == "stopped" and meta[-1]["left"] == 5
    assert len(out.with_name("test.jsonl.raw.jsonl").read_text().splitlines()) == 4  # 3 answers + the 402
    assert "402" in out.with_name("test.jsonl.errors.jsonl").read_text()

    state["answers_left"] = 100
    calls_before = state["chat_calls"]
    api.main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 8 and len({r["request_id"] for r in rows}) == 8
    assert state["chat_calls"] - calls_before == 5  # the 3 answered requests are not sent again
    assert json.loads(out.with_name("test.jsonl.meta.json").read_text())[-1]["status"] == "finished"
    server.shutdown()
