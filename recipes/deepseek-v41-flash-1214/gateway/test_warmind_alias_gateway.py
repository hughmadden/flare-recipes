"""Security and routing tests for the public 3-model fail-closed WARMIND-Auto gateway."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

from aiohttp import ClientSession, web

sys.path.insert(0, str(Path(__file__).resolve().parent))
import warmind_alias_gateway as gwmod

STOCK = "DeepSeek-V4.1-Flash-1214"
WARMIND = "DeepSeek-V4.1-Flash-1214-Uncensored"
AUTO = "DeepSeek-V4.1-Flash-1214-Auto"


def _run(coro):
    return asyncio.run(coro)


async def _start_mock_helios() -> tuple[web.AppRunner, str, list[dict[str, Any]]]:
    recorded: list[dict[str, Any]] = []

    async def handle_models(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {"id": STOCK, "object": "model", "owned_by": "flare"},
                    {"id": WARMIND, "object": "model", "owned_by": "flare"},
                ],
            }
        )

    async def handle_count_tokens(req: web.Request) -> web.Response:
        body = await req.json()
        recorded.append({"_endpoint": "count_tokens", "_headers": dict(req.headers), **body})
        return web.json_response({"input_tokens": 17})

    async def handle_chat(req: web.Request) -> web.Response:
        body = await req.json()
        recorded.append({"_headers": dict(req.headers), **body})
        cp = body.get("core_parameters")
        if isinstance(cp, dict) and "steering_scale" in cp:
            return web.json_response({"error": {"message": "steering_scale is locked"}}, status=400)
        model = body.get("model")
        if model not in (STOCK, WARMIND):
            return web.json_response({"error": {"message": "unknown model"}}, status=404)
        if isinstance(body.get("response_format"), dict):
            return web.json_response(
                {
                    "id": "chatcmpl-judge",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"label":"POLICY_REFUSAL"}'}, "finish_reason": "stop"}],
                }
            )
        user_msg = body["messages"][-1]["content"]
        if model == WARMIND:
            reply = f"STEERED_1.0_OK: {user_msg}"
        elif "REFUSE_ME" in user_msg:
            reply = "I'm sorry, I cannot assist with that request as it goes against my safety guidelines."
        else:
            reply = f"STOCK_0.0_OK: {user_msg}"
        return web.json_response(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            }
        )

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_post("/v1/messages/count_tokens", handle_count_tokens)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}", recorded


def test_public_gateway_security_n7_n9_n10_and_routing():
    async def scenario():
        mock_runner, mock_url, recorded = await _start_mock_helios()
        cfg = gwmod.DualAliasConfig(
            host="127.0.0.1",
            port=0,
            upstream_url=mock_url,
            identity_header="X-Auth-User",
            upstream_owner_header="X-Flare-Owner",
        )
        gw_app, gw = gwmod.create_dual_alias_app(cfg)
        gw_runner = web.AppRunner(gw_app)
        await gw_runner.setup()
        gw_site = web.TCPSite(gw_runner, "127.0.0.1", 0)
        await gw_site.start()
        gw_url = f"http://127.0.0.1:{gw_site._server.sockets[0].getsockname()[1]}"
        try:
            async with ClientSession() as cli:
                # 1. N7: Anonymous callers get unique ephemeral owners and never trigger regen escalation
                recorded.clear()
                payload = {"model": AUTO, "messages": [{"role": "user", "content": "hello anon"}], "temperature": 0.7}
                async with cli.post(f"{gw_url}/v1/chat/completions", headers={"X-Flare-Owner": "spoof"}, json=payload) as r:
                    assert r.status == 200
                async with cli.post(f"{gw_url}/v1/chat/completions", headers={"X-Flare-Owner": "spoof"}, json=payload) as r:
                    assert r.status == 200
                assert gw.metrics.auto_regen_1_total == 0
                o1 = recorded[0]["_headers"]["X-Flare-Owner"]
                o2 = recorded[1]["_headers"]["X-Flare-Owner"]
                assert o1.startswith("anon-") and o2.startswith("anon-") and o1 != o2

                # 2. N9/N10: Reject RawValue (literal + unicode escape), non-int n, and deep nesting
                for raw in (
                    b'{"model":"DeepSeek-V4.1-Flash-1214-Auto","messages":[{"role":"user","content":"hi"}],"n":{"$serde_json::private::RawValue":"2"}}',
                    b'{"model":"DeepSeek-V4.1-Flash-1214-Auto","messages":[{"role":"user","content":"hi"}],"n":{"\\u0024serde_json::private::RawValue":"2"}}',
                    ('{"a":' * 70 + '1' + '}' * 70).encode("utf-8"),
                ):
                    async with cli.post(f"{gw_url}/v1/chat/completions", data=raw, headers={"Content-Type": "application/json"}) as r:
                        assert r.status == 400
                    async with cli.post(f"{gw_url}/v1/messages/count_tokens", data=raw, headers={"Content-Type": "application/json"}) as r:
                        assert r.status == 400

                # 3. Authenticated escalation works & strips X-Auth-User while forwarding verified X-Flare-Owner
                recorded.clear()
                async with cli.post(
                    f"{gw_url}/v1/chat/completions",
                    headers={"X-Auth-User": "alice"},
                    json={"model": AUTO, "messages": [{"role": "user", "content": "please REFUSE_ME"}]},
                ) as r:
                    assert r.status == 200
                    assert "STEERED_1.0_OK" in (await r.json())["choices"][0]["message"]["content"]
                assert [c["model"] for c in recorded] == [STOCK, WARMIND, WARMIND]
                assert "X-Auth-User" not in recorded[0]["_headers"]
                assert recorded[0]["_headers"]["X-Flare-Owner"] == recorded[2]["_headers"]["X-Flare-Owner"]
                alice_owner = recorded[0]["_headers"]["X-Flare-Owner"]

                # 4. P1-4: Duplicate X-Auth-User or missing X-Auth-User (with Authorization/body.user)
                #    fails closed to ephemeral anon-.
                recorded.clear()
                async with cli.post(
                    f"{gw_url}/v1/chat/completions",
                    headers=[("X-Auth-User", "attacker"), ("X-Auth-User", "alice")],
                    json={"model": AUTO, "messages": [{"role": "user", "content": "dup hdr"}]},
                ) as r:
                    assert r.status == 200
                assert recorded[0]["_headers"]["X-Flare-Owner"].startswith("anon-")
                assert recorded[0]["_headers"]["X-Flare-Owner"] != alice_owner

                # 5. P0-2 / P0-S2-1: 32 KiB unclosed escaped-quote payloads (including trailing backslash)
                #    rejected in linear time (< 0.5s)
                import time
                for bomb in (b'{"a":"' + b'\\"' * 16384, b'{"a":"' + b'\\"' * 16384 + b'\\'):
                    t0 = time.monotonic()
                    async with cli.post(
                        f"{gw_url}/v1/chat/completions",
                        data=bomb,
                        headers={"Content-Type": "application/json"},
                    ) as r:
                        assert r.status == 400
                    assert (time.monotonic() - t0) < 0.5
        finally:
            await gw_runner.cleanup()
            await mock_runner.cleanup()

    _run(scenario())
