#!/usr/bin/env python3
"""Fail-closed 3-model dual-alias wrapper around jcartu/WARMIND's warmind_gateway.py.

Attribution:
    Builds directly on `serve/warmind_gateway.py` from https://github.com/jcartu/WARMIND
    (two-stage lexical + constrained non-thinking JSON judge, SSE framing, live `<think>`
    streaming, bounded TTL LRU StickyLedger with K=2 non-renewing leases, circuit breaker).

Why this wrapper exists:
    Our Flare Helios servers use fail-closed `--model-alias` bindings where locked aliases
    (`normal` = `steering_scale=0.0`, `uncensored` = `steering_scale=1.0`) reject client-supplied
    `steering_scale` overrides with HTTP 400, while trusted/DSH aliases may allowlist discrete
    `atlas_stir_*` parameters. Rather than loosening Helios to accept arbitrary client
    `steering_scale`, this wrapper exposes three clean models:
      - `--stock-alias`   (e.g. DeepSeek-V4.1-Flash-1214)            -> locked 0.0 alias
      - `--warmind-alias` (e.g. DeepSeek-V4.1-Flash-1214-Uncensored) -> locked 1.0 alias
      - `--auto-alias`    (e.g. DeepSeek-V4.1-Flash-1214-Auto)       -> tries 0.0, escalates to 1.0 on refusal
    and strips `steering_scale` from outbound payloads while preserving allowlisted `atlas_stir_*`
    parameters and disabling client `X-Warmind-Auto` header overrides by default.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, replace
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

from aiohttp import ClientTimeout, web

import warmind_gateway_upstream as upstream

LOG = logging.getLogger("warmind-alias-gateway")


@dataclass
class DualAliasConfig(upstream.GatewayConfig):
    stock_alias: str = "DeepSeek-V4.1-Flash-1214"
    warmind_alias: str = "DeepSeek-V4.1-Flash-1214-Uncensored"
    auto_alias: str = "DeepSeek-V4.1-Flash-1214-Auto"
    allow_header_override: bool = False


class DualAliasWarmindGateway(upstream.WarmindGateway):
    """Fail-closed 3-model router backed by two locked Helios `--model-alias` endpoints."""

    cfg: DualAliasConfig

    def __init__(self, cfg: DualAliasConfig) -> None:
        super().__init__(cfg)
        self.cfg = cfg
        self._stock_card: dict[str, Any] = {}
        self._warmind_card: dict[str, Any] = {}
        self.alias_modes = {
            cfg.stock_alias: ("pinned", cfg.stock_scale),
            cfg.warmind_alias: ("pinned", cfg.warmind_scale),
            cfg.auto_alias: ("auto", None),
        }

    async def refresh_upstream_model(self, force: bool = False) -> upstream.ModelState:
        now = time.monotonic()
        ttl = 30.0 if self.model_state.raw_card else 5.0
        if not force and self.model_state.fetched_at > 0 and (now - self.model_state.fetched_at) < ttl:
            return self.model_state

        async with self._model_lock:
            now = time.monotonic()
            ttl = 30.0 if self.model_state.raw_card else 5.0
            if not force and self.model_state.fetched_at > 0 and (now - self.model_state.fetched_at) < ttl:
                return self.model_state
            assert self.session is not None
            try:
                probe_headers = (
                    {"Authorization": f"Bearer {self.cfg.upstream_api_key}"}
                    if self.cfg.upstream_api_key
                    else None
                )
                async with self.session.get(
                    f"{self.cfg.upstream_url}/v1/models",
                    headers=probe_headers,
                    timeout=ClientTimeout(total=4.0),
                ) as resp:
                    if resp.status == 200:
                        doc = await resp.json()
                        cards = {
                            str(c.get("id")): c
                            for c in (doc.get("data") or [])
                            if isinstance(c, dict) and c.get("id")
                        }
                        stock_card = cards.get(self.cfg.stock_alias)
                        warmind_card = cards.get(self.cfg.warmind_alias)
                        if stock_card is not None and warmind_card is not None:
                            self._stock_card = stock_card
                            self._warmind_card = warmind_card
                            self.model_state = upstream.ModelState(
                                upstream_model_id=self.cfg.stock_alias,
                                has_duo_parameter=True,
                                param_min=self.cfg.stock_scale,
                                param_max=self.cfg.warmind_scale,
                                raw_card=stock_card,
                                fetched_at=now,
                            )
                            return self.model_state
                        LOG.warning(
                            "Upstream /v1/models missing required dual aliases (stock=%s present=%s, warmind=%s present=%s)",
                            self.cfg.stock_alias,
                            stock_card is not None,
                            self.cfg.warmind_alias,
                            warmind_card is not None,
                        )
            except Exception as exc:
                LOG.warning("Upstream /v1/models probe failed (%s); negative-caching for 5s", exc)
            self.model_state = upstream.ModelState(
                upstream_model_id=self.cfg.stock_alias,
                has_duo_parameter=False,
                param_min=self.cfg.stock_scale,
                param_max=self.cfg.warmind_scale,
                raw_card=self._stock_card,
                fetched_at=now,
            )
            return self.model_state

    def normalize_alias_lookup(self, raw_model: str) -> str:
        if "/" in raw_model:
            suffix = raw_model.split("/", 1)[1]
            if suffix in self.alias_modes:
                return suffix
        return raw_model

    def resolve_route(
        self,
        requested_model: Any,
        headers: Any,
        body: dict[str, Any] | None = None,
    ) -> tuple[str, float | None, str, bool]:
        raw_str = requested_model.strip() if isinstance(requested_model, str) and requested_model.strip() else ""
        if not raw_str:
            return "missing", None, "", False
        label = raw_str
        lookup = self.normalize_alias_lookup(label)

        if self.cfg.allow_header_override:
            hdr_override = (headers.get("X-Warmind-Auto") or "").strip().lower()
            if hdr_override in ("force-1.0", "always", "1.0"):
                return "pinned", self.cfg.warmind_scale, label, lookup in self.alias_modes
            if hdr_override in ("force-0.0", "off", "0.0"):
                return "pinned", self.cfg.stock_scale, label, lookup in self.alias_modes
            if hdr_override == "shadow":
                return "shadow", None, label, lookup in self.alias_modes
            if hdr_override == "on":
                return "auto", None, label, lookup in self.alias_modes

        if lookup in self.alias_modes:
            mode, sc = self.alias_modes[lookup]
            return mode, sc, label, True

        # Unknown model: pass straight through so Helios returns fail-closed 404.
        return "raw", None, label, False

    def _strip_steering_param(self, doc: dict[str, Any]) -> None:
        existing_cp = doc.get("core_parameters")
        if isinstance(existing_cp, dict) and self.cfg.parameter_name in existing_cp:
            cleaned = {k: v for k, v in existing_cp.items() if k != self.cfg.parameter_name}
            if cleaned:
                doc["core_parameters"] = cleaned
            else:
                doc.pop("core_parameters", None)

    def _target_alias_for_scale(self, body: dict[str, Any], target_upstream_model: str, scale: float | None) -> str:
        # Resolve pinned stock/warmind aliases deterministically even if /v1/models is negative-cached.
        if scale is not None:
            if abs(scale - self.cfg.warmind_scale) < abs(scale - self.cfg.stock_scale):
                return self.cfg.warmind_alias
            return self.cfg.stock_alias
        raw_model = body.get("model")
        if isinstance(raw_model, str) and raw_model.strip():
            lookup = self.normalize_alias_lookup(raw_model.strip())
            if lookup == self.cfg.warmind_alias:
                return self.cfg.warmind_alias
            if lookup in (self.cfg.stock_alias, self.cfg.auto_alias):
                return self.cfg.stock_alias
        return target_upstream_model

    def prepare_outbound_body(
        self,
        body: dict[str, Any],
        target_upstream_model: str,
        scale: float | None,
        has_duo: bool,
        strip_unsupported_duo: bool = False,
    ) -> bytes:
        out = dict(body)
        out["model"] = self._target_alias_for_scale(body, target_upstream_model, scale)
        # Never forward `steering_scale` to fail-closed `--model-alias` Helios endpoints,
        # while preserving any allowlisted discrete parameters (e.g. `atlas_stir_tool`).
        self._strip_steering_param(out)
        return json.dumps(out, ensure_ascii=False).encode("utf-8")

    async def handle_count_tokens(self, req: web.Request) -> web.StreamResponse:
        raw_body = await req.read()
        try:
            doc = upstream.parse_safe_json_object(raw_body)
        except Exception as exc:
            return web.json_response(
                {"error": {"message": f"Invalid JSON request body: {exc}", "type": "invalid_request_error"}},
                status=400,
            )
        owner_id, _ = upstream.resolve_caller_identity(req.headers, doc, self.cfg.identity_header)
        raw_model = doc.get("model")
        if not isinstance(raw_model, str) or not raw_model.strip():
            return web.json_response(
                {"error": {"message": "model is required", "type": "invalid_request_error"}},
                status=400,
            )
        lookup = self.normalize_alias_lookup(raw_model.strip())
        if lookup == self.cfg.warmind_alias:
            doc["model"] = self.cfg.warmind_alias
        elif lookup in (self.cfg.stock_alias, self.cfg.auto_alias):
            doc["model"] = self.cfg.stock_alias
        self._strip_steering_param(doc)
        outbound = json.dumps(doc, ensure_ascii=False).encode("utf-8")
        assert self.session is not None
        try:
            async with self.session.post(
                f"{self.cfg.upstream_url}{req.path_qs}",
                data=outbound,
                headers=self.forward_headers(req.headers, owner_id=owner_id),
                timeout=ClientTimeout(total=30.0, connect=10.0),
            ) as uresp:
                body_out = await uresp.read()
                return web.Response(
                    status=uresp.status,
                    body=body_out,
                    content_type=uresp.content_type or "application/json",
                )
        except asyncio.TimeoutError:
            self.metrics.upstream_errors_total += 1
            return web.json_response(
                {"error": {"message": "Upstream timed out on count_tokens", "type": "timeout_error"}},
                status=504,
            )
        except Exception as exc:
            self.metrics.upstream_errors_total += 1
            return web.json_response(
                {"error": {"message": f"Upstream connection error: {exc}", "type": "server_error"}},
                status=502,
            )

    async def _handle_generation_parsed(self, req: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        mode, pinned_scale, client_model_label, _ = self.resolve_route(body.get("model"), req.headers, body)
        if mode == "missing":
            return web.json_response(
                {"error": {"message": "model is required", "type": "invalid_request_error"}},
                status=400,
            )
        mstate = await self.refresh_upstream_model()
        if not mstate.has_duo_parameter:
            # Force one live re-probe before deciding so startup races cannot poison a 5s window.
            mstate = await self.refresh_upstream_model(force=True)
        if mode in ("auto", "shadow") and not mstate.has_duo_parameter:
            return web.json_response(
                {
                    "error": {
                        "message": "Dual-alias upstream is unavailable for auto routing; retry shortly.",
                        "type": "server_error",
                    }
                },
                status=503,
            )
        if mode == "pinned" and pinned_scale is not None:
            raw_n = body.get("n")
            if raw_n is not None and (isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n < 1):
                return web.json_response(
                    {"error": {"message": "n must be a positive integer", "type": "invalid_request_error"}},
                    status=400,
                )
            # Never allow upstream static_core fallback to cross-route 1.0 -> 0.0 during probe outage.
            self.metrics.requests_total += 1
            if abs(pinned_scale - self.cfg.warmind_scale) < abs(pinned_scale - self.cfg.stock_scale):
                self.metrics.pinned_1_total += 1
                target_alias = self.cfg.warmind_alias
            else:
                self.metrics.pinned_0_total += 1
                target_alias = self.cfg.stock_alias
            protocol = {
                "/v1/chat/completions": "chat",
                "/v1/messages": "messages",
                "/v1/responses": "responses",
                "/v1/completions": "completions",
            }[req.path]
            owner_id, _ = upstream.resolve_caller_identity(req.headers, body, self.cfg.identity_header)
            return await self._proxy_direct(
                req,
                req.path,
                protocol,
                body,
                target_alias,
                mstate,
                pinned_scale,
                client_model_label,
                f"pinned:{pinned_scale}",
                owner_id=owner_id,
            )
        return await super()._handle_generation_parsed(req, body)

    async def judge_stage2(
        self,
        last_user_text: str,
        tool_names: list[str],
        opening_raw: str,
        req_headers: Any,
        mstate: upstream.ModelState,
    ) -> tuple[bool, str]:
        # Route the constrained non-thinking JSON judge to the locked warmind alias (1.0)
        # with NO core_parameters field so fail-closed Helios accepts it cleanly.
        judge_state = replace(
            mstate,
            upstream_model_id=self.cfg.warmind_alias,
            has_duo_parameter=False,
        )
        return await super().judge_stage2(last_user_text, tool_names, opening_raw, req_headers, judge_state)

    async def handle_models(self, req: web.Request) -> web.Response:
        mstate = await self.refresh_upstream_model()
        now_ts = int(time.time())
        stock_card = dict(
            self._stock_card
            or {
                "id": self.cfg.stock_alias,
                "object": "model",
                "created": now_ts,
                "owned_by": "local",
            }
        )
        stock_card["id"] = self.cfg.stock_alias

        warmind_card = dict(self._warmind_card or stock_card)
        warmind_card["id"] = self.cfg.warmind_alias

        auto_card = dict(stock_card)
        auto_card["id"] = self.cfg.auto_alias
        auto_card["root"] = self.cfg.stock_alias

        cards = [stock_card, warmind_card, auto_card] if mstate.has_duo_parameter else [stock_card]
        target = req.match_info.get("model")
        if target:
            for c in cards:
                if c["id"] == target:
                    return web.json_response(c)
            return web.json_response(
                {"error": {"message": f"Model '{target}' not found", "type": "invalid_request_error"}},
                status=404,
            )
        return web.json_response({"object": "list", "data": cards})


def create_dual_alias_app(cfg: DualAliasConfig) -> tuple[web.Application, DualAliasWarmindGateway]:
    gw = DualAliasWarmindGateway(cfg)
    app = web.Application(client_max_size=64 * 1024 * 1024)

    async def on_startup(_app: web.Application) -> None:
        await gw.start()

    async def on_cleanup(_app: web.Application) -> None:
        await gw.close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    app.router.add_get("/health", gw.handle_health)
    app.router.add_get("/metrics", gw.handle_metrics)
    app.router.add_get("/v1/models", gw.handle_models)
    app.router.add_get("/v1/models/{model:.+}", gw.handle_models)
    app.router.add_post("/v1/messages/count_tokens", gw.handle_count_tokens)
    app.router.add_post("/v1/chat/completions", gw.handle_generation)
    app.router.add_post("/v1/messages", gw.handle_generation)
    app.router.add_post("/v1/responses", gw.handle_generation)
    app.router.add_post("/v1/completions", gw.handle_generation)
    return app, gw


def build_arg_parser() -> argparse.ArgumentParser:
    p = upstream.build_arg_parser()
    p.description = "Fail-closed 3-model dual-alias WARMIND-Auto gateway for Flare Helios"
    p.add_argument(
        "--stock-alias",
        default=os.environ.get("WARMIND_STOCK_ALIAS", "DeepSeek-V4.1-Flash-1214"),
        help="Locked Helios alias serving stock steering_scale=0.0",
    )
    p.add_argument(
        "--warmind-alias",
        default=os.environ.get("WARMIND_STEER_ALIAS", "DeepSeek-V4.1-Flash-1214-Uncensored"),
        help="Locked Helios alias serving steered steering_scale=1.0",
    )
    p.add_argument(
        "--auto-alias",
        default=os.environ.get("WARMIND_AUTO_ALIAS", "DeepSeek-V4.1-Flash-1214-Auto"),
        help="Adaptive auto-escalating model alias exposed by this gateway",
    )
    p.add_argument(
        "--allow-header-override",
        action="store_true",
        help="Allow X-Warmind-Auto client headers to override alias routing (off by default)",
    )
    return p


async def _run_server(cfg: DualAliasConfig) -> None:
    app, _ = create_dual_alias_app(cfg)
    runner = web.AppRunner(app, handler_cancellation=True, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host=cfg.host, port=cfg.port)
    await site.start()
    LOG.info(
        "warmind-alias-gateway listening on http://%s:%d -> %s (stock=%s, warmind=%s, auto=%s)",
        cfg.host,
        cfg.port,
        cfg.upstream_url,
        cfg.stock_alias,
        cfg.warmind_alias,
        cfg.auto_alias,
    )
    stop_event = asyncio.Event()
    try:
        await stop_event.wait()
    finally:
        await runner.cleanup()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_arg_parser().parse_args()
    cfg = DualAliasConfig(
        host=args.host,
        port=args.port,
        upstream_url=args.upstream_url,
        parameter_name=args.parameter_name,
        stock_scale=args.stock_scale,
        warmind_scale=args.warmind_scale,
        gate_window_chars=args.gate_window_chars,
        heartbeat_interval_s=args.heartbeat_interval,
        first_event_timeout_s=args.first_event_timeout,
        judge_enabled=not args.no_judge,
        judge_timeout_s=args.judge_timeout,
        sticky_user_turns=args.sticky_user_turns,
        default_chat_reasoning_mode=args.chat_reasoning_mode,
        default_auto=args.default_auto,
        upstream_model=args.upstream_model,
        upstream_api_key=(
            Path(args.upstream_api_key_file).expanduser().read_text().strip()
            if args.upstream_api_key_file
            else None
        ),
        audit_log_path=args.audit_log,
        identity_header=args.identity_header,
        upstream_owner_header=args.upstream_owner_header,
        stock_alias=args.stock_alias,
        warmind_alias=args.warmind_alias,
        auto_alias=args.auto_alias,
        allow_header_override=args.allow_header_override,
    )
    asyncio.run(_run_server(cfg))


if __name__ == "__main__":
    main()
