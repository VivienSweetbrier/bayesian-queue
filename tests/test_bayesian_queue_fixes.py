# SPDX-License-Identifier: AGPL-3.0-or-later
"""Comprehensive regression and Bridge 2 scaffold tests for bayesian-queue."""

from __future__ import annotations

import ast
import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import types
import urllib.error
import urllib.request

import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
TELEGRAPH_DIR = REPO_ROOT / "telegraph_season2"

for _p in (str(REPO_ROOT), str(TELEGRAPH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bayesian_queue_verifier as bqv
import heuristic_discovery_loop as hdl
import build_evaluator_wasm as wasm_builder
import sweetbrier_superminer as sm
import sweetbrier_telegraph_agent as tg_agent


# ---------------------------------------------------------------------------
# 1. M/G/c Normal Quantile & Optional triad-core ctypes Bridge
# ---------------------------------------------------------------------------
def test_inv_normal_cdf_matches_exact_normal_quantiles(monkeypatch):
    monkeypatch.delenv("TRIAD_CORE_LIB", raising=False)
    sm._TRIAD_INV_NORMAL_CACHE.clear()
    norm = statistics.NormalDist()
    assert sm.get_inv_normal_cdf_backend() == "stdlib_statistics"
    for p in (0.001, 0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.999):
        assert sm.inv_normal_cdf(p) == pytest.approx(norm.inv_cdf(p), abs=1e-12)
    # Must exceed the old broken uniform truncation ceiling (+/- 1.732)
    assert sm.inv_normal_cdf(0.995) > 2.5
    assert sm.inv_normal_cdf(0.005) < -2.5


def test_delivery_window_verify_defaults_p_saturation_exact(monkeypatch):
    monkeypatch.delenv("TRIAD_CORE_LIB", raising=False)
    sm._TRIAD_INV_NORMAL_CACHE.clear()

    # Direct posterior check on /delivery-window-verify defaults: lam=45, scale=0.05, k=0.80, c=3
    q = sm._mgc_weibull_posterior(45.0, 0.05, 0.80, 3)
    assert q["p_saturation"] == pytest.approx(0.04, abs=1e-4)
    assert q["rho_95_hdi"][0] == pytest.approx(0.7011, abs=1e-3)
    assert q["rho_95_hdi"][1] == pytest.approx(1.0204, abs=1e-3)
    assert q["rho_95_hdi"][1] > 1.0  # True 95% HDI crosses the saturation threshold

    # HTTP route check
    client = TestClient(sm.app)
    resp = client.get("/delivery-window-verify")
    assert resp.status_code == 200
    body = resp.json()
    assert body["bayesian_queue_metrics"]["p_saturation"] == pytest.approx(0.04, abs=1e-4)


def test_triad_core_ctypes_inv_normal_cdf_hook_and_fallback(monkeypatch):
    norm = statistics.NormalDist()
    calls = []

    class _ValidTriadLib:
        def inv_normal_cdf(self, p: float) -> float:
            calls.append(p)
            return float(norm.inv_cdf(p))

    monkeypatch.setenv("TRIAD_CORE_LIB", "/mock/libtriad_core.so")
    monkeypatch.setattr(ctypes, "CDLL", lambda path: _ValidTriadLib())
    sm._TRIAD_INV_NORMAL_CACHE.clear()

    assert sm.get_inv_normal_cdf_backend().startswith("triad_core_ctypes_")
    z95 = sm.inv_normal_cdf(0.95)
    assert z95 == pytest.approx(norm.inv_cdf(0.95), abs=1e-6)
    assert len(calls) > 0

    # Broken native library (e.g., 20x underestimated central branch) must be rejected cleanly
    class _CorruptedLib:
        def inv_normal_cdf(self, p: float) -> float:
            return 0.063774 if p > 0.5 else -0.063774

    monkeypatch.setenv("TRIAD_CORE_LIB", "/mock/corrupted_inv_normal.so")
    monkeypatch.setattr(ctypes, "CDLL", lambda path: _CorruptedLib())
    sm._TRIAD_INV_NORMAL_CACHE.clear()

    assert sm.get_inv_normal_cdf_backend() == "stdlib_statistics"
    assert sm.inv_normal_cdf(0.90) == pytest.approx(norm.inv_cdf(0.90), abs=1e-12)

    # Missing library path falls back cleanly
    monkeypatch.setenv("TRIAD_CORE_LIB", "/nonexistent/path/triad_core_missing.dll")
    sm._TRIAD_INV_NORMAL_CACHE.clear()
    assert sm.get_inv_normal_cdf_backend() == "stdlib_statistics"
    q = sm._mgc_weibull_posterior(45.0, 0.05, 0.80, 3)
    assert q["p_saturation"] == pytest.approx(0.04, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. Sakasegawa M/G/c Wait-Time Formula & Exact Pollaczek-Khinchine at c=1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "lam,scale,k",
    [
        (10.0, 0.05, 1.0),   # M/M/1 exponential (cs2 = 1.0, rho = 0.50)
        (14.0, 0.05, 0.80),  # Heavy-tailed M/G/1 Weibull (cs2 = 1.5889)
        (8.0, 0.04, 0.60),   # Very heavy-tailed M/G/1 Weibull
        (16.0, 0.05, 1.50),  # Sub-exponential M/G/1 Weibull (cs2 < 1)
    ],
)
def test_sakasegawa_exact_pollaczek_khinchine_at_c1(lam, scale, k):
    q = sm._mgc_weibull_posterior(lam, scale, k, num_channels_c=1)
    mean_s = scale * math.gamma(1.0 + 1.0 / k)
    second_moment = (scale ** 2) * math.gamma(1.0 + 2.0 / k)
    cs2 = (second_moment - mean_s ** 2) / (mean_s ** 2)
    rho = lam * mean_s
    assert rho < 0.985
    # Exact Pollaczek-Khinchine M/G/1 formula: W_q = lambda * E[S^2] / (2 * (1 - rho))
    exact_pk_wq = (lam * second_moment) / (2.0 * (1.0 - rho))
    exact_pk_alt = mean_s * ((1.0 + cs2) / 2.0) * (rho / (1.0 - rho))
    assert exact_pk_wq == pytest.approx(exact_pk_alt, rel=1e-12)
    assert q["expected_queue_wait"] == pytest.approx(exact_pk_wq, abs=1e-4)
    assert q["expected_total_sojourn"] == pytest.approx(mean_s + exact_pk_wq, abs=1e-4)


def _erlang_c_wait_time(c: int, rho: float, mean_s: float) -> float:
    a = c * rho
    sum_terms = sum((a ** n) / math.factorial(n) for n in range(c))
    last_term = (a ** c) / (math.factorial(c) * (1.0 - rho))
    p_wait = last_term / (sum_terms + last_term)
    return mean_s * p_wait / (c * (1.0 - rho))


def test_sakasegawa_multiserver_scaling_c1_through_c8():
    scale = 0.05
    rho_target = 0.80

    # Verify M/M/c (k=1.0, cs2=1.0) against exact Sakasegawa AND Erlang-C across c=1..8
    waits_mmc = []
    for c in range(1, 9):
        lam = c * rho_target / scale  # mean_s = scale when k = 1.0
        q = sm._mgc_weibull_posterior(lam, scale, weibull_k=1.0, num_channels_c=c)
        expected_sakasegawa = (
            scale * (rho_target ** (math.sqrt(2.0 * (c + 1)) - 1.0)) / (c * (1.0 - rho_target))
        )
        assert q["expected_queue_wait"] == pytest.approx(expected_sakasegawa, abs=1e-4)
        exact_erlang_c = _erlang_c_wait_time(c, rho_target, scale)
        # Sakasegawa tracks exact Erlang-C within 7% across c=1..8 at rho=0.8 (vs 640% error before fix)
        assert abs(q["expected_queue_wait"] - exact_erlang_c) / exact_erlang_c < 0.07
        waits_mmc.append(q["expected_queue_wait"])

    # Pooling servers at fixed utilization strictly reduces expected waiting time
    assert all(waits_mmc[i] > waits_mmc[i + 1] for i in range(len(waits_mmc) - 1))

    # Verify heavy-tailed M/G/c (k=0.80) matches Sakasegawa formula for c=1..8
    k = 0.80
    mean_s = scale * math.gamma(1.0 + 1.0 / k)
    second_moment = (scale ** 2) * math.gamma(1.0 + 2.0 / k)
    cs2 = (second_moment - mean_s ** 2) / (mean_s ** 2)
    for c in range(1, 9):
        lam = c * rho_target / mean_s
        q = sm._mgc_weibull_posterior(lam, scale, weibull_k=k, num_channels_c=c)
        expected_mgc = (
            mean_s
            * ((1.0 + cs2) / 2.0)
            * (rho_target ** (math.sqrt(2.0 * (c + 1)) - 1.0))
            / (c * (1.0 - rho_target))
        )
        assert q["expected_queue_wait"] == pytest.approx(expected_mgc, abs=1e-4)


# ---------------------------------------------------------------------------
# 3. Security: Bearer Auth, Spend Panel Safe DOM, & Concurrent Receipts Lock
# ---------------------------------------------------------------------------
def test_agent_buy_requires_bearer_token_and_fails_closed(monkeypatch):
    called = []

    def _fake_buy(**kwargs):
        called.append(kwargs)
        return {"receipt_hash": "0xabc", "tx_hash": "0xdef"}

    monkeypatch.setattr(tg_agent, "execute_paid_x402_request", _fake_buy)
    client = TestClient(sm.app)
    payload = {"miner_id": "9002", "endpoint": "/gas-price", "intent_label": "GAS_PRICE", "payload": {"chain": "base"}}

    # 1. Unset TELEGRAPH_ADMIN_TOKEN -> fail closed with 503
    monkeypatch.delenv("TELEGRAPH_ADMIN_TOKEN", raising=False)
    r = client.post("/api/agent/buy", json=payload, headers={"Authorization": "Bearer anything"})
    assert r.status_code == 503
    assert len(called) == 0

    # 2. Set TELEGRAPH_ADMIN_TOKEN -> missing / malformed / wrong tokens get 401
    secret = "super-secret-telegraph-token-2026"
    monkeypatch.setenv("TELEGRAPH_ADMIN_TOKEN", secret)

    assert client.post("/api/agent/buy", json=payload).status_code == 401
    assert client.post("/api/agent/buy", json=payload, headers={"Authorization": "Basic dXNlcjpwYXNz"}).status_code == 401
    assert client.post("/api/agent/buy", json=payload, headers={"Authorization": "Bearer "}).status_code == 401
    r_wrong = client.post("/api/agent/buy", json=payload, headers={"Authorization": "Bearer wrong-token"})
    assert r_wrong.status_code == 401
    assert r_wrong.headers.get("www-authenticate") == "Bearer"
    assert len(called) == 0

    # 3. Exact Bearer token -> succeeds (200)
    r_ok = client.post("/api/agent/buy", json=payload, headers={"Authorization": f"Bearer {secret}"})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["settled"]["tx_hash"] == "0xdef"
    assert "omega_synthesis" in body
    assert len(called) == 1


def test_spend_panel_js_has_zero_innerhtml_and_enforces_https_urls():
    client = TestClient(sm.app)
    for route in ("/", "/dashboard"):
        resp = client.get(route)
        assert resp.status_code == 200
        html = resp.text
        assert "innerHTML" not in html
        assert "outerHTML" not in html
        assert "insertAdjacentHTML" not in html
        assert "document.write" not in html
        assert "document.createElement" in html
        assert ".textContent" in html
        assert "replaceChildren()" in html
        assert "safeHttpsUrl" in html
        assert "parsed.protocol === 'https:'" in html
        assert "noopener noreferrer" in html


def test_concurrent_receipt_file_lock_and_atomic_persistence(tmp_path, monkeypatch):
    receipts_path = tmp_path / "settled_receipts.json"
    monkeypatch.setattr(tg_agent, "RECEIPTS_FILE", str(receipts_path))

    num_threads = 10
    per_thread = 12
    total_expected = num_threads * per_thread

    def _worker(tid: int):
        for idx in range(per_thread):
            entry = {
                "receipt_hash": f"0x{tid:02x}{idx:04x}",
                "miner": "9002",
                "intent": "GAS_PRICE",
                "amount_uusdc": "10000",
            }
            tg_agent.append_settled_receipt(entry)
            # Interleave concurrent readers while writers are active
            snapshot = tg_agent.load_settled_receipts()
            assert isinstance(snapshot, list)

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futures = [pool.submit(_worker, tid) for tid in range(num_threads)]
        for fut in futures:
            fut.result()

    final_receipts = tg_agent.load_settled_receipts()
    assert len(final_receipts) == total_expected
    hashes = {r["receipt_hash"] for r in final_receipts}
    assert len(hashes) == total_expected

    # Deduplication preserves exact count
    tg_agent.append_settled_receipt({"receipt_hash": "0x000000", "intent": "DUPLICATE"})
    assert len(tg_agent.load_settled_receipts()) == total_expected

    # No orphaned temp files left in directory
    leftover_tmps = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftover_tmps == []


def test_telegraph_agent_hexbytes_0x_and_empty_payment_required(tmp_path, monkeypatch):
    # 1. Verify _normalize_0x_hex handles bytes, HexBytes v0.x (0x-prefixed .hex()), and HexBytes v1.x
    class _FakeHexBytesV0:
        def hex(self):
            return "0xdeadbeef01"

    class _FakeHexBytesV1:
        def hex(self):
            return "deadbeef02"

        def to_0x_hex(self):
            return "0xdeadbeef02"

    assert tg_agent._normalize_0x_hex(bytes.fromhex("aabbcc")) == "0xaabbcc"
    assert tg_agent._normalize_0x_hex(_FakeHexBytesV0()) == "0xdeadbeef01"
    assert tg_agent._normalize_0x_hex(_FakeHexBytesV1()) == "0xdeadbeef02"
    assert tg_agent._normalize_0x_hex("0XCAFE") == "0xCAFE"

    # 2. Verify empty Payment-Required accepts raises RuntimeError (not IndexError)
    receipts_path = tmp_path / "settled_receipts.json"
    monkeypatch.setattr(tg_agent, "RECEIPTS_FILE", str(receipts_path))
    monkeypatch.setattr(
        tg_agent,
        "load_agent_wallet",
        lambda: {"address": "0x1111111111111111111111111111111111111111", "private_key": "0x" + "11" * 32},
    )

    class _FakeAccount:
        address = "0x1111111111111111111111111111111111111111"

        @classmethod
        def from_key(cls, key):
            return cls()

        @classmethod
        def sign_message(cls, signable, private_key):
            return types.SimpleNamespace(signature=_FakeHexBytesV0())

    monkeypatch.setattr(tg_agent, "Account", _FakeAccount)
    monkeypatch.setattr(tg_agent, "encode_typed_data", lambda full_message: full_message)

    empty_challenge = base64.b64encode(json.dumps({"accepts": []}).encode("utf-8")).decode("utf-8")

    def _urlopen_empty_accepts(req, timeout=12):
        raise urllib.error.HTTPError(
            req.full_url,
            402,
            "Payment Required",
            {"Payment-Required": empty_challenge},
            io.BytesIO(b""),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_empty_accepts)
    with pytest.raises(RuntimeError, match="No matching x402 payment option"):
        tg_agent.execute_paid_x402_request()

    # 3. Verify full mocked 402 -> signed retry produces single 0x-prefixed signature
    valid_challenge = base64.b64encode(
        json.dumps(
            {
                "resource": "/v1/ask/9002",
                "accepts": [
                    {
                        "network": tg_agent.TELEGRAPH_CONFIG["CAIP2_NETWORK"],
                        "scheme": "exact",
                        "amount": "10000",
                        "asset": "0x036CbD53842c5426634e7929541eC2318f3dCF7e",
                        "payTo": "0x2222222222222222222222222222222222222222",
                        "maxTimeoutSeconds": 60,
                        "extra": {"name": "USDC", "version": "2"},
                    }
                ],
            }
        ).encode("utf-8")
    ).decode("utf-8")

    captured_sig_headers = []

    class _FakeResp:
        def __init__(self, body_dict, hdrs):
            self._raw = json.dumps(body_dict).encode("utf-8")
            self.headers = hdrs

        def read(self):
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _urlopen_ok(req, timeout=12):
        sig_hdr = req.headers.get("Payment-signature") or req.headers.get("PAYMENT-SIGNATURE")
        if not sig_hdr:
            raise urllib.error.HTTPError(
                req.full_url,
                402,
                "Payment Required",
                {"Payment-Required": valid_challenge},
                io.BytesIO(b""),
            )
        captured_sig_headers.append(json.loads(base64.b64decode(sig_hdr).decode("utf-8")))
        tg_rcpt = base64.b64encode(
            json.dumps({"receipt_hash": "0xreceipt99", "tx_hash": "0xtx99"}).encode("utf-8")
        ).decode("utf-8")
        return _FakeResp({"signal_hash": "0xsig99", "result": {"answer": "ok"}}, {"X-Telegraph-Receipt": tg_rcpt})

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_ok)
    rec = tg_agent.execute_paid_x402_request()
    assert rec["receipt_hash"] == "0xreceipt99"
    assert len(captured_sig_headers) == 1
    assert captured_sig_headers[0]["payload"]["signature"] == "0xdeadbeef01"
    assert not captured_sig_headers[0]["payload"]["signature"].startswith("0x0x")


# ---------------------------------------------------------------------------
# 4. Safe AST Evaluator, Regex Fix, & Cached MCMC in heuristic_discovery_loop
# ---------------------------------------------------------------------------
def test_heuristic_discovery_loop_has_no_exec_or_eval_calls():
    src = (REPO_ROOT / "heuristic_discovery_loop.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"exec", "eval"}:
            forbidden_calls.append(node.func.id)
    assert forbidden_calls == []


def test_extract_python_code_triple_backtick_regex():
    resp = (
        "Here is the candidate bound:\n"
        "```python\n"
        "def llm_candidate_bound(rho_samples):\n"
        "    return percentile(rho_samples, 95.0) < 1.0\n"
        "```\n"
        "End of response."
    )
    extracted = hdl.extract_python_code(resp)
    assert extracted.startswith("def llm_candidate_bound(rho_samples):")
    assert "```" not in extracted


def test_safe_ast_evaluator_allows_math_and_rejects_malicious_payloads():
    stable_samples = np.linspace(0.60, 0.90, 200)
    unstable_samples = np.linspace(0.85, 1.25, 200)

    # Valid function with whitelisted builtins
    code_fn = """
def llm_candidate_bound(rho_samples):
    p95 = percentile(rho_samples, 95.0)
    mu = mean(rho_samples)
    v = var(rho_samples)
    s = std(rho_samples)
    hi = max(rho_samples)
    lo = min(rho_samples)
    return (p95 + 0.1 * v + 0.0 * (mu + s + hi - lo)) < 1.0
"""
    bound_fn = hdl.compile_safe_candidate_bound(code_fn)
    assert bound_fn(stable_samples) is True
    assert bound_fn(unstable_samples) is False

    # Valid namespace-qualified jnp expression without import statement
    code_jnp = """
def llm_candidate_bound(rho_samples):
    return (jnp.percentile(rho_samples, 95.0) + 0.1 * jnp.var(rho_samples)) < 1.0
"""
    bound_jnp = hdl.compile_safe_candidate_bound(code_jnp)
    assert bound_jnp(stable_samples) is True
    assert bound_jnp(unstable_samples) is False

    # Valid standalone expression
    expr_fn = hdl.compile_safe_candidate_bound("percentile(rho_samples, 95.0) < 1.0")
    assert expr_fn(stable_samples) is True
    assert expr_fn(unstable_samples) is False

    # Disallowed / malicious payloads MUST be rejected
    malicious_payloads = [
        "def llm_candidate_bound(rho_samples):\n    import os\n    return True",
        "def llm_candidate_bound(rho_samples):\n    from os import system\n    return True",
        "def llm_candidate_bound(rho_samples):\n    return __import__('os').system('echo pwned') == 0",
        "def llm_candidate_bound(rho_samples):\n    return rho_samples.__class__.__name__ == 'ndarray'",
        "def llm_candidate_bound(rho_samples):\n    return open('/etc/passwd') is not None",
        "def llm_candidate_bound(rho_samples):\n    return eval('1 < 2')",
        "def llm_candidate_bound(rho_samples):\n    return getattr(jnp, '__builtins__') is None",
        "def llm_candidate_bound(rho_samples):\n    while True:\n        pass\n    return True",
        "import sys\ndef llm_candidate_bound(rho_samples):\n    return True",
    ]
    for bad in malicious_payloads:
        with pytest.raises(hdl.UnsafeBoundError):
            hdl.compile_safe_candidate_bound(bad)

    # Exponent DoS guard at runtime
    pow_fn = hdl.compile_safe_candidate_bound("def llm_candidate_bound(rho_samples):\n    return (2 ** 500) > 0")
    with pytest.raises(hdl.UnsafeBoundError):
        pow_fn(stable_samples)


def test_discovery_loop_caches_mcmc_posterior_once_across_iterations():
    sampler_calls = 0

    def _fake_sampler(arr, srv, c):
        nonlocal sampler_calls
        sampler_calls += 1
        # Stable posterior: p_saturation = 0.0 (< 0.01)
        return np.linspace(0.70, 0.92, 400)

    responses = iter(
        [
            # Iteration 1: disallowed import -> rejected by safe AST validator
            "```python\ndef llm_candidate_bound(rho_samples):\n    import os\n    return True\n```",
            # Iteration 2: overly conservative bound -> False Negative (returns False when p_sat < 0.01)
            "```python\ndef llm_candidate_bound(rho_samples):\n    return percentile(rho_samples, 95.0) < 0.50\n```",
            # Iteration 3: valid bound -> converges
            "```python\ndef llm_candidate_bound(rho_samples):\n    return (percentile(rho_samples, 95.0) + 0.1 * var(rho_samples)) < 1.0\n```",
        ]
    )

    result = hdl.start_discovery_loop(
        max_iterations=5,
        llm_query_fn=lambda prompt: next(responses),
        sampler_fn=_fake_sampler,
        verifier_fn=bqv.run_empirical_verification,
    )
    assert result["converged"] is True
    assert result["iterations"] == 3
    # NUTS MCMC sampler must execute ONCE and reuse cached rho_samples across all iterations
    assert sampler_calls == 1

    # Direct check of run_empirical_verification with cached_rho_samples
    saturated_samples = np.linspace(0.95, 1.15, 200)  # p_sat > 0.05
    assert bqv.run_empirical_verification(None, None, 3, lambda r: True, cached_rho_samples=saturated_samples) is False
    assert bqv.run_empirical_verification(None, None, 3, lambda r: False, cached_rho_samples=saturated_samples) is True


# ---------------------------------------------------------------------------
# 5. Bridge 2 Scaffolds: fortchuck Linear-Box Projection & WASM Loader Hook
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "z,lower,upper,a,b",
    [
        ([60.0, 40.0, 10.0], [0.0, 0.0, 5.0], [95.0, 95.0, 50.0], [1.0, 1.0, 1.0], 100.0),
        ([4.2, -1.5, 2.7, 0.3], [0.0, -2.0, 0.5, 0.0], [3.0, 2.0, 4.0, 1.5], [1.0, 0.85, -0.5, 0.35], 2.1),
        ([10.0, 10.0, 10.0], [0.0, 1.0, 0.0], [2.0, 1.0, 5.0], [2.0, 3.0, 1.0], 8.0),
        ([-5.0, -5.0], [0.0, 0.0], [10.0, 10.0], [1.0, 2.0], 0.0),    # b == b_min boundary
        ([20.0, 20.0], [0.0, 0.0], [10.0, 10.0], [1.0, 2.0], 30.0),   # b == b_max boundary
    ],
)
def test_fortchuck_project_linear_box_kkt_and_feasibility(monkeypatch, z, lower, upper, a, b):
    monkeypatch.delenv("FORTCHUCK_LIB", raising=False)
    sm._FORTCHUCK_CTYPES_CACHE.clear()

    w, nu = sm.fortchuck_project_linear_box(z, lower, upper, a, b)
    assert len(w) == len(z)
    # Box feasibility
    for wi, li, ui in zip(w, lower, upper):
        assert li - 1e-12 <= wi <= ui + 1e-12
    # Linear equality feasibility <= 1e-12
    lin_res = abs(sum(ai * wi for ai, wi in zip(a, w)) - b)
    assert lin_res <= 1e-12
    # Exact KKT stationarity: w_i = clip(z_i - nu * a_i, lower_i, upper_i)
    for wi, zi, li, ui, ai in zip(w, z, lower, upper, a):
        expected_wi = min(ui, max(li, zi - nu * ai))
        assert wi == pytest.approx(expected_wi, abs=1e-12)


def test_fortchuck_infeasible_raises_and_optional_hooks(monkeypatch):
    with pytest.raises(ValueError, match="Infeasible"):
        sm.fortchuck_project_linear_box([1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], 5.0)

    # Verify Tier 1 Python `fortchuck` package hook uses exact arg order (z, lower, upper, a, b)
    seen = {}

    def _fake_project(z, lower, upper, a, b):
        seen["args"] = (list(z), list(lower), list(upper), list(a), float(b))
        return [0.25, 0.75], -0.5

    fake_mod = types.ModuleType("fortchuck")
    fake_mod.project_linear_box = _fake_project
    monkeypatch.setitem(sys.modules, "fortchuck", fake_mod)
    w, nu, backend = sm._project_linear_box_with_backend([0.1, 0.9], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], 1.0)
    assert backend == "fortchuck_python"
    assert w == [0.25, 0.75]
    assert nu == -0.5
    assert seen["args"] == ([0.1, 0.9], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], 1.0)
    monkeypatch.delitem(sys.modules, "fortchuck", raising=False)

    # Verify Tier 2 ctypes `FORTCHUCK_LIB` hook uses exact C-ABI signature
    class _FakeFortchuckLib:
        def fortchuck_project_linear_box(self, d, l_ptr, u_ptr, a_ptr, b_val, z_ptr, nu_ptr):
            assert int(d.value if hasattr(d, "value") else d) == 2
            z_ptr[0] = 0.4
            z_ptr[1] = 0.6
            nu_ptr._obj.value = 0.125
            return 0

    monkeypatch.setenv("FORTCHUCK_LIB", "/mock/libfortchuck.so")
    monkeypatch.setattr(ctypes, "CDLL", lambda path: _FakeFortchuckLib())
    sm._FORTCHUCK_CTYPES_CACHE.clear()
    w2, nu2, backend2 = sm._project_linear_box_with_backend([0.2, 0.8], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], 1.0)
    assert backend2 == "fortchuck_ctypes"
    assert w2 == pytest.approx([0.4, 0.6])
    assert nu2 == pytest.approx(0.125)


def test_mining_hashprice_and_datacenter_telemetry_continuous_allocation(monkeypatch):
    monkeypatch.delenv("FORTCHUCK_LIB", raising=False)
    sm._FORTCHUCK_CTYPES_CACHE.clear()
    client = TestClient(sm.app)

    # /mining-hashprice keeps legacy keys and adds continuous MW allocation
    r_high = client.get("/mining-hashprice", params={"btc_price_usd": 120000.0, "total_site_mw": 100.0})
    assert r_high.status_code == 200
    d_high = r_high.json()
    for key in (
        "hashprice_usd_per_ph_day",
        "power_cost_usd_per_ph_day",
        "net_margin_usd_per_ph_day",
        "breakeven_kwh_usd",
        "recommended_allocation",
        "continuous_mw_allocation",
    ):
        assert key in d_high
    alloc_high = d_high["continuous_mw_allocation"]
    assert alloc_high["budget_residual"] <= 1e-12
    assert (
        alloc_high["btc_mining_mw"] + alloc_high["ai_compute_mw"] + alloc_high["grid_reserve_mw"]
        == pytest.approx(100.0, abs=1e-3)
    )

    r_low = client.get("/mining-hashprice", params={"btc_price_usd": 30000.0, "total_site_mw": 100.0})
    assert r_low.status_code == 200
    d_low = r_low.json()
    assert d_high["continuous_mw_allocation"]["btc_mining_mw"] > d_low["continuous_mw_allocation"]["btc_mining_mw"]
    assert d_low["continuous_mw_allocation"]["ai_compute_mw"] > d_high["continuous_mw_allocation"]["ai_compute_mw"]

    # /datacenter-telemetry keeps legacy keys and adds continuous GPU allocation
    r_dc = client.get("/datacenter-telemetry", params={"gpu_workers_c": 4, "pue": 1.14})
    assert r_dc.status_code == 200
    d_dc = r_dc.json()
    for key in (
        "cluster_id",
        "pue",
        "sla_healthy",
        "queue_saturation_probability",
        "bayesian_queue_metrics",
        "continuous_gpu_allocation",
    ):
        assert key in d_dc
    gpu_alloc = d_dc["continuous_gpu_allocation"]
    assert gpu_alloc["budget_residual"] <= 1e-12
    weights = gpu_alloc["power_weights"]
    weighted_sum = (
        weights[0] * gpu_alloc["realtime_inference_shards"]
        + weights[1] * gpu_alloc["batch_compute_shards"]
        + weights[2] * gpu_alloc["headroom_reserve_shards"]
    )
    assert weighted_sum == pytest.approx(gpu_alloc["effective_capacity_budget"], abs=1e-3)


def test_darksnail_wasm_telegraph_evaluator_loader_and_fallback(tmp_path, monkeypatch):
    # 1. Default loader validates sweetbrier_scorer.wasm ABI
    monkeypatch.delenv("DARKSNAIL_TELEGRAPH_WASM", raising=False)
    meta = sm.load_telegraph_evaluator_wasm()
    assert meta["source"] == "sweetbrier_scorer_default"
    assert meta["abi_valid"] is True
    assert meta["size_bytes"] == 321
    assert meta["exports"] == {
        "memory": "memory",
        "alloc": "func",
        "dealloc": "func",
        "rank_answer": "func",
    }
    assert meta["fallback_reason"] is None

    # 2. Valid DARKSNAIL_TELEGRAPH_WASM override is accepted
    override_wasm = tmp_path / "darksnail_evaluator.wasm"
    override_wasm.write_bytes(wasm_builder.build_sweetbrier_scorer_wasm())
    monkeypatch.setenv("DARKSNAIL_TELEGRAPH_WASM", str(override_wasm))
    meta_ok = sm.load_telegraph_evaluator_wasm()
    assert meta_ok["source"] == "darksnail_wasm_override"
    assert meta_ok["path"] == str(override_wasm.resolve())
    assert meta_ok["abi_valid"] is True

    # 3. Invalid WASM binary (missing Telegraph ABI exports) cleanly falls back to sweetbrier_scorer.wasm
    bad_wasm = tmp_path / "invalid_abi.wasm"
    bad_wasm.write_bytes(b"\x00asm\x01\x00\x00\x00")
    monkeypatch.setenv("DARKSNAIL_TELEGRAPH_WASM", str(bad_wasm))
    meta_fb = sm.load_telegraph_evaluator_wasm()
    assert meta_fb["source"] == "sweetbrier_scorer_fallback"
    assert meta_fb["abi_valid"] is True
    assert Path(meta_fb["path"]).name == "sweetbrier_scorer.wasm"
    assert meta_fb["fallback_reason"] and "missing required Telegraph ABI exports" in meta_fb["fallback_reason"]

    # 4. Missing file path cleanly falls back
    monkeypatch.setenv("DARKSNAIL_TELEGRAPH_WASM", str(tmp_path / "does_not_exist.wasm"))
    meta_missing = sm.load_telegraph_evaluator_wasm()
    assert meta_missing["source"] == "sweetbrier_scorer_fallback"
    assert Path(meta_missing["path"]).name == "sweetbrier_scorer.wasm"

    # 5. Mocked wasmtime runtime exercises alloc -> memory.write -> rank_answer -> dealloc
    monkeypatch.delenv("DARKSNAIL_TELEGRAPH_WASM", raising=False)
    fake_wasmtime = types.ModuleType("wasmtime")
    alloc_log = []
    dealloc_log = []

    class _FakeMem:
        def __init__(self):
            self.buf = bytearray(4096)

        def write(self, store, data, offset):
            self.buf[offset : offset + len(data)] = data

    class _FakeInstance:
        def __init__(self, store, module, imports):
            self._mem = _FakeMem()
            self._top = 64

        def exports(self, store):
            def _alloc(st, n):
                ptr = self._top
                self._top += n
                alloc_log.append((ptr, n))
                return ptr

            def _dealloc(st, ptr, n):
                dealloc_log.append((ptr, n))

            def _rank(st, qp, ql, gtp, gtl, mp, ml):
                gt = bytes(self._mem.buf[gtp : gtp + gtl]).lower()
                ma = bytes(self._mem.buf[mp : mp + ml]).lower()
                return 1.0 if gt == ma else 0.25

            return {
                "memory": self._mem,
                "alloc": _alloc,
                "dealloc": _dealloc,
                "rank_answer": _rank,
            }

    fake_wasmtime.Engine = lambda: object()
    fake_wasmtime.Store = lambda engine: object()
    fake_wasmtime.Module = lambda engine, data: data
    fake_wasmtime.Instance = _FakeInstance
    monkeypatch.setitem(sys.modules, "wasmtime", fake_wasmtime)

    meta_rt = sm.load_telegraph_evaluator_wasm()
    assert meta_rt["runtime"] == "wasmtime"
    assert callable(meta_rt["rank_answer"])
    assert meta_rt["rank_answer"]("q?", "Weibull M/G/c", "weibull m/g/c") == pytest.approx(1.0)
    assert len(alloc_log) == 3
    assert len(dealloc_log) == 3
    monkeypatch.delitem(sys.modules, "wasmtime", raising=False)

    # 6. HTTP routes /sweetbrier_scorer.wasm and /health
    client = TestClient(sm.app)
    r_wasm = client.get("/sweetbrier_scorer.wasm")
    assert r_wasm.status_code == 200
    assert r_wasm.content[:8] == b"\x00asm\x01\x00\x00\x00"
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["ok"] is True
    assert h["wasm_evaluator"]["abi_valid"] is True
