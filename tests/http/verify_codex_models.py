"""Offline HTTP checks for key-scoped, version-independent Codex model cards."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from verify_dispatch_timing import free_port


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.server.hits.append(self.path)
        self.send_response(500)
        self.end_headers()

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.hits.append((self.path, payload))
        if "/v1beta/models/" not in self.path or self.path.startswith("/unavailable/"):
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"fixture upstream unavailable","code":503}}')
            return
        value = {"candidates": [{
            "content": {"role": "model", "parts": [{"text": "OK"}]}, "finishReason": "STOP",
        }], "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}}
        stream = ":streamGenerateContent" in self.path
        body = (("data: " + json.dumps(value) + "\n\n") if stream else json.dumps(value)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def verify(binary):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    upstream.hits = []
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    assets = Path(__file__).resolve().parents[2] / "assets/codex"
    templates = json.loads((assets / "codex_models_pro_0_153_2.json").read_text())["models"]
    gpt_6_2_prompt = (assets / "gpt-6.2-instructions.md").read_text(encoding="utf-8")
    astra_messages = json.loads((assets / "gpt-6.3-astra-messages.json").read_text(encoding="utf-8"))
    astra_prompt = astra_messages.pop("instructions_template")
    known = {model["slug"]: model for model in templates}
    levels = ["low", "medium", "high"]
    gemini_efforts = {
        "gemini-4-neon": ("high", levels + ["xhigh"]),
        "gemini-4-hydrogen": ("high", levels + ["xhigh"]),
        "gemini-4-carbon": ("medium", levels),
        "gemini-4-argon": ("medium", levels),
        "mixed-gemini": ("medium", levels),
    }
    expected = {
        "gpt-6-astra", "gpt-6-sol", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra",
        "gpt-5.6-sol", "codex-auto-review",
        "claude-opus-5", "gemini-3.8-flash", "grok-4.6", "deepseek-v4-pro", "deepseek-v4-flash", "custom-chat",
    } | gemini_efforts.keys()
    excluded = {
        "gpt-image-2", "gpt-image-2.5", "gemini-embedding-001", "text-embedding-004",
        "gemini-3.1-flash-image", "gemini-2.5-flash-tts", "sora-2", "seedance-2-0",
    }
    bulk_models = {f"bulk-chat-{i}" for i in range(44)}
    with tempfile.TemporaryDirectory(prefix="uni-codex-models-") as directory:
        root = Path(directory)
        port = free_port()
        base = f"http://127.0.0.1:{upstream.server_port}"

        def provider(name, models, **extra):
            return {"provider": name, "base_url": base + "/v1/responses",
                    "engine": "gpt", "api": "fixture-upstream-key", "model": models, **extra}

        config = {
            "providers": [
                provider("primary", sorted((expected - gemini_efforts.keys()) | excluded)
                         + [{"gpt-image-2.5": "masked-media"}]),
                provider("native-gemini",
                         sorted(gemini_efforts.keys() - {"mixed-gemini"})
                         + [{"gemini-4-neon": "mixed-gemini"}],
                         base_url=base + "/v1beta", engine="gemini"),
                provider("responses-gemini", [{"google/gemini-4-argon": "mixed-gemini"}],
                         engine="codex"),
                provider("unavailable-gemini", ["gemini-4-neon"],
                         base_url=base + "/unavailable/v1beta", engine="gemini"),
                provider("fallback", ["gpt-6-sol"]),
                provider("private", ["private-model"]),
                provider("bulk", sorted(bulk_models)),
                provider("blocked", ["blocked-model"], exclude_endpoints=["/v1/responses"]),
                provider("systemone", ["jev-latest"], engine="typesafe"),
            ],
            "api_keys": [
                {"api": "admin-fixture", "model": ["all"]},
                {"api": "business-fixture", "model": ["primary/*", "fallback/*", "blocked/*", "systemone/*",
                                                      "native-gemini/*", "responses-gemini/*"]},
                {"api": "gemini-only-fixture", "model": ["native-gemini/mixed-gemini"]},
                {"api": "gemini-fallback-fixture", "model": ["unavailable-gemini/gemini-4-neon",
                                                           "native-gemini/gemini-4-neon"],
                 "preferences": {"SCHEDULING_ALGORITHM": "fixed_priority"}},
                {"api": "restricted-fixture", "model": ["primary/gpt-6-sol"]},
                {"api": "nested-fixture", "model": ["restricted-fixture/*"]},
                {"api": "media-fixture", "model": ["primary/gpt-image-2.5", "primary/gemini-embedding-001"]},
                {"api": "other-fixture", "model": ["private/*"]},
                {"api": "bulk-fixture", "model": ["bulk/*"]},
            ],
        }
        config_path = root / "api.json"
        config_path.write_text(json.dumps(config))
        original = config_path.read_bytes()
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("FACTS_", "UNI_API_CONTROL_RESTORE_", "OTEL_", "FUGUE_OTEL_"))
               and k != "CONFIG_URL"}
        env.update(PORT=str(port), DISABLE_DATABASE="true", UNI_API_CONFIG_PATH=str(config_path),
                   RUST_RESPONSES_CONFIG_SNAPSHOT_PATH=str(root / "snapshot.json"),
                   UNI_API_SHARED_MEMORY_RESERVATION_PATH=str(root / "ledger"),
                   RUST_REQUEST_SPOOL_DIRECTORY=str(root / "spool"),
                   RUST_REQUEST_SPOOL_DISK_RESERVE_BPS="0", RUST_REQUEST_SPOOL_INODE_RESERVE_BPS="0",
                   NO_PROXY="127.0.0.1,localhost")

        def call(path, key="business-fixture", body=None, headers=None, method=None):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            request_headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
            request_headers.update(headers or {})
            try:
                connection.request(method or ("GET" if body is None else "POST"), path,
                                   None if body is None else json.dumps(body), request_headers)
                response = connection.getresponse()
                raw = response.read()
                return response.status, {k.lower(): v for k, v in response.getheaders()}, raw
            finally:
                connection.close()

        def slugs(key="business-fixture"):
            status, _, body = call("/v1/models?client_version=arbitrary", key)
            assert status == 200, (status, body)
            return {model["slug"] for model in json.loads(body)["models"]}

        with (root / "gateway.log").open("w+") as log:
            process = subprocess.Popen([str(binary)], cwd=root, env=env, stdout=log, stderr=log)
            try:
                for _ in range(160):
                    try:
                        if call("/healthz")[0] == 200:
                            break
                    except OSError:
                        pass
                    time.sleep(.05)
                else:
                    raise AssertionError("fixture did not become ready")
                baseline = None
                baseline_etag = None
                for version in ["", "0.1.0", "0.153.2", "0.155.1", "999.999.999", "future-version"]:
                    status, headers, raw = call("/v1/models?client_version=" + version)
                    assert status == 200 and headers["x-uni-api-models-source"] == "key-scoped-catalog"
                    assert int(headers["content-length"]) == len(raw)
                    assert b"uni-api" not in raw.lower()
                    assert "private" in headers["cache-control"]
                    assert "x-uni-api-models-snapshot-client-version" not in headers
                    assert "x-uni-api-models-upstream-etag" not in headers
                    if baseline is None:
                        baseline, baseline_etag = raw, headers["etag"]
                    assert raw == baseline and headers["etag"] == baseline_etag, version
                cards = {model["slug"]: model for model in json.loads(baseline)["models"]}
                assert set(cards) == expected, (set(cards), expected)
                # Even known GPT cards and their aliases must not inherit
                # advertised speeds from their prompt/metadata templates.
                assert all(not card.get("service_tiers") and not card.get("additional_speed_tiers")
                           and "default_service_tier" not in card for card in cards.values())
                for slug in expected & known.keys():
                    before, after = known[slug], cards[slug]
                    messages = before.get("model_messages") or {}
                    prompt = messages.get("instructions_template") or before["base_instructions"]
                    assert after["base_instructions"] == prompt, slug
                    for field, value in messages.items():
                        if field not in {"instructions_template", "instructions_variables"} and value is not None:
                            assert after["model_messages"][field] == value, (slug, field)
                    for field in ["context_window", "max_context_window", "supported_reasoning_levels",
                                  "visibility", "supports_parallel_tool_calls"]:
                        assert after[field] == before[field], (slug, field)
                assert cards["gpt-6-astra"]["context_window"] == 600000
                assert cards["gpt-6-astra"]["max_context_window"] == 872000
                for slug in expected - known.keys():
                    card = cards[slug]
                    assert card["display_name"] == slug
                    if slug.startswith("gpt-"):
                        expected_prompt = {
                            "gpt-6.2-astra": gpt_6_2_prompt,
                            "gpt-6.2-sol": gpt_6_2_prompt,
                            "gpt-6.3-astra": astra_prompt,
                        }.get(slug, known["gpt-5.6-sol"]["base_instructions"])
                        assert card["base_instructions"] == expected_prompt, slug
                        expected_levels = known["gpt-5.6-sol"]["supported_reasoning_levels"]
                        if slug == "gpt-6.3-astra":
                            assert card["input_modalities"] == ["text", "image", "audio"]
                            expected_levels = expected_levels + [{"effort": "persistent", "description": "Keep working on long-running tasks"}]
                        assert card["supported_reasoning_levels"] == expected_levels
                    else:
                        assert card["base_instructions"] == gpt_6_2_prompt, slug
                        if slug in gemini_efforts:
                            default, supported = gemini_efforts[slug]
                            assert card["default_reasoning_level"] == default, slug
                            assert [level["effort"] for level in card["supported_reasoning_levels"]] == supported, slug
                            assert all(level["description"] for level in card["supported_reasoning_levels"]), slug
                        else:
                            assert card["supported_reasoning_levels"] == []
                        assert card["experimental_supported_tools"] == []
                        assert card["context_window"] == 272000
                        assert card["max_context_window"] == 872000
                        assert card["supports_reasoning_summary_parameter"] is False
                        assert "service_tiers" not in card
                        assert "use_responses_lite" not in card
                        assert "tool_mode" not in card
                    if slug == "gpt-6.3-astra":
                        assert card["model_messages"] == astra_messages
                    else:
                        assert "model_messages" not in card
                status, codex_headers, codex_body = call("/v1/codex/models")
                assert status == 200
                assert codex_body == baseline
                assert b"uni-api" not in codex_body.lower()
                assert codex_headers["x-uni-api-models-source"] == "key-scoped-catalog"
                assert int(codex_headers["content-length"]) == len(codex_body)
                status, bulk_headers, raw = call("/v1/codex/models", "bulk-fixture")
                assert status == 200 and int(bulk_headers["content-length"]) == len(raw)
                assert len(raw) > 1024 * 1024
                bulk_cards = json.loads(raw)["models"]
                assert {card["slug"] for card in bulk_cards} == bulk_models
                assert all(card["base_instructions"] == gpt_6_2_prompt for card in bulk_cards)
                assert call("/v1/codex/models", "bulk-fixture", headers={"If-None-Match": bulk_headers["etag"]})[0] == 304
                status, _, raw = call("/v1/models?client_version=another",
                                      headers={"If-None-Match": "W/" + baseline_etag})
                assert status == 304 and not raw
                status, _, raw = call("/v1/codex/models", headers={"If-None-Match": baseline_etag})
                assert status == 304 and not raw
                assert slugs("restricted-fixture") == {"gpt-6-sol"}
                status, _, raw = call("/v1/codex/models", "gemini-only-fixture")
                assert status == 200
                [only_card] = json.loads(raw)["models"]
                assert only_card["slug"] == "mixed-gemini"
                assert only_card["base_instructions"] == gpt_6_2_prompt
                assert only_card["default_reasoning_level"] == "high"
                assert [level["effort"] for level in only_card["supported_reasoning_levels"]] == levels + ["xhigh"]
                for model in ["gemini-4-carbon", "gemini-4-argon"]:
                    status, _, raw = call("/v1/responses", body={
                        "model": model, "input": "test", "reasoning": {"effort": "xhigh"},
                    })
                    assert status == 400 and b"does not support reasoning effort xhigh" in raw, (status, raw)
                assert slugs("nested-fixture") == {"gpt-6-sol"}
                assert slugs("media-fixture") == set()
                assert slugs("other-fixture") == {"private-model"}
                assert slugs("admin-fixture") == expected | {"private-model"} | bulk_models
                assert call("/v1/models?client_version=1", "invalid")[0] == 403
                assert call("/v1/models?client_version=1", "")[0] == 403
                # A key with fewer grants cannot reuse another key's ETag.
                assert call("/v1/models?client_version=1", "restricted-fixture",
                            headers={"If-None-Match": baseline_etag})[0] == 200
                status, _, ordinary = call("/v1/models")
                ids = {model["id"] for model in json.loads(ordinary)["data"]}
                assert status == 200 and excluded <= ids
                assert "jev-latest" in ids and "blocked-model" in ids

                scope = "__uni_console_global_preferences__"
                context_preference = "/preferences/codex_model_context_overrides"
                def context_settings():
                    status, _, raw = call("/v1/channel-settings?provider=" + scope, "admin-fixture")
                    assert status == 200, raw
                    return json.loads(raw)

                def change_context(changes, method="PATCH"):
                    suffix = "/validate" if method == "POST" else ""
                    return call("/v1/channel-settings" + suffix, "admin-fixture", {
                        "revision": context_settings()["revision"], "operation_id": str(uuid.uuid4()),
                        "changes": [{"provider": scope, **changes}],
                    }, method=method)

                view = context_settings()
                assert view["codex_model_context_defaults"]["gemini-4-neon"]["context_window"] == 272000
                assert "gpt-image-2.5" not in view["codex_model_context_defaults"]
                assert call("/v1/channel-settings?provider=" + scope)[0] == 403
                for setting in [{"context_window": 872001}, {"context_window": 200000, "auto_compact_token_limit": 180001},
                                {"context_window": "200000"}, {"max_context_window": 200000}]:
                    invalid = {"set": {context_preference: {"gemini-4-neon": setting}}}
                    assert change_context(invalid, method="POST")[0] == 400, invalid

                overrides = {"set": {context_preference: {
                    "gemini-4-neon": {"context_window": 200000, "auto_compact_token_limit": 175000},
                    "mixed-gemini": {"auto_compact_token_limit": 160000},
                }}}
                assert change_context(overrides, method="POST")[0] == 200
                assert call("/v1/codex/models")[2] == baseline
                status, _, raw = change_context(overrides)
                assert status == 200, raw
                for path in ["/v1/codex/models", "/v1/models?client_version=", "/v1/models?client_version=0.153.2"]:
                    status, headers, raw = call(path, headers={"If-None-Match": baseline_etag})
                    assert status == 200 and headers["etag"] != baseline_etag, (status, raw)
                    expected_cards = [dict(card) for card in json.loads(baseline)["models"]]
                    for card in expected_cards:
                        card.update(overrides["set"][context_preference].get(card["slug"], {}))
                    assert json.loads(raw) == {"models": expected_cards}
                    assert call(path, headers={"If-None-Match": headers["etag"]})[0] == 304
                assert slugs("restricted-fixture") == {"gpt-6-sol"}
                assert call("/v1/models")[2] == ordinary
                status, _, raw = change_context({"remove": [context_preference]})
                assert status == 200, raw
                assert call("/v1/codex/models", headers={"If-None-Match": baseline_etag})[0] == 304

                def controls():
                    status, _, raw = call("/v1/channel-controls", "admin-fixture")
                    assert status == 200
                    return json.loads(raw)

                key_id = "key-" + hashlib.sha256(b"business-fixture").hexdigest()

                def disable(providers):
                    status, _, body = call("/v1/channel-controls", "admin-fixture", {
                        "revision": controls()["revision"], "action": "set", "api_key_id": key_id,
                        "model": "gpt-6-sol", "order": [], "disabled": providers,
                    })
                    assert status == 200, body

                disable(["primary"])
                assert "gpt-6-sol" in slugs()  # Another permitted route remains.
                disable(["primary", "fallback"])
                assert "gpt-6-sol" not in slugs()
                assert "gpt-6-sol" in slugs("restricted-fixture")
                disable([])
                status, _, body = call("/v1/temporary-channels", "admin-fixture", {
                    "revision": controls()["revision"], "api_key_id": key_id,
                    "provider": "sub2api-temporary-fixture", "base_url": base + "/v1/responses",
                    "api_key": "temporary-upstream", "models": ["new-temporary-model"], "position": 1,
                })
                assert status == 200, body
                assert slugs() == expected | {"new-temporary-model"}
                assert "new-temporary-model" not in slugs("admin-fixture")
                assert not upstream.hits, upstream.hits
                for model, (_, supported) in gemini_efforts.items():
                    if model == "mixed-gemini":
                        continue
                    for effort in supported:
                        status, _, raw = call("/v1/responses", body={
                            "model": model, "input": "test", "reasoning": {"effort": effort},
                        })
                        assert status == 200, (model, effort, status, raw)
                        path, wire = upstream.hits.pop()
                        assert "/models/" + model + ":" in path, path
                        assert wire["generationConfig"]["thinkingConfig"] == {"thinkingLevel": effort.upper()}, wire
                status, _, raw = call("/v1/responses", "gemini-fallback-fixture", body={
                    "model": "gemini-4-neon", "input": "test", "reasoning": {"effort": "xhigh"},
                })
                assert status == 200, (status, raw)
                assert len(upstream.hits) == 2 and upstream.hits[0][0].startswith("/unavailable/"), upstream.hits
                assert all(wire["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "XHIGH"}
                           for _, wire in upstream.hits), upstream.hits
                assert config_path.read_bytes() == original
                print("PASS Codex catalog: per-key/nested grants, aliases, modality exclusions, "
                      "all client versions identical, 600k Astra, template metadata, ETag, "
                      "local disable/fallback/temporary scope, ordinary catalog unchanged, "
                      "no discovery calls, Gemini 4 levels and exact fallback wire, context overrides and rollback")
            except Exception:
                log.flush()
                print((root / "gateway.log").read_text()[-6000:])
                raise
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    upstream.shutdown()
    upstream.server_close()


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
