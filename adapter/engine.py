"""vLLM request steering for the new engine (0.35-style OffloadingConnector).

Route A: HTTP proxy in front of `vllm serve`. Adds session_id / request_id /
kv_transfer_params and issues warming completions for prefetch.

Route B hooks (KV hints) are available when an AsyncLLM handle is injected.
"""
from __future__ import annotations

import json
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .contract import SessionPromptState


@dataclass
class ForwardResult:
    body: dict[str, Any]
    request_id: str
    session_id: str
    prompt_token_ids: list[int]
    internal: bool


class EngineProxy:
    """Forwards /v1/completions to stock vLLM and tracks per-session prompts."""

    def __init__(
        self,
        vllm_url: str = 'http://127.0.0.1:8000/v1/completions',
        *,
        model: str | None = None,
        timeout: float = 600.0,
        enable_kv_hints: bool = False,
    ):
        self.vllm_url = vllm_url
        self.model = model
        self.timeout = timeout
        self.enable_kv_hints = enable_kv_hints
        self.sessions: dict[str, SessionPromptState] = {}
        self._inflight: dict[str, str] = {}  # request_id -> session_id
        self._warming: dict[str, str] = {}  # request_id -> session_id
        # Optional AsyncLLM-like object with .generate(...) for Route B.
        self.async_llm: Any = None

    @property
    def inflight_sessions(self) -> set[str]:
        return set(self._inflight.values()) | set(self._warming.values())

    def is_warming(self, request_id: str) -> bool:
        return request_id in self._warming

    def remember_prompt(self, session_id: str, prompt: list[int], *, context_version: int = 0, model: str | None = None) -> None:
        state = self.sessions.setdefault(session_id, SessionPromptState())
        state.prompt_token_ids = list(prompt)
        state.context_version = context_version
        if model:
            state.model = model
        elif self.model:
            state.model = self.model

    def prepare_user_body(self, body: dict[str, Any]) -> tuple[dict[str, Any], str, str, list[int]]:
        """Map generator body (`user` = session) onto new-vLLM session_id fields."""
        payload = dict(body)
        session_id = payload.pop('user', None) or payload.get('session_id')
        if not session_id:
            raise ValueError('Completion body needs user or session_id.')
        request_id = payload.get('request_id') or uuid.uuid4().hex
        payload['request_id'] = request_id
        payload['session_id'] = session_id
        prompt = payload.get('prompt')
        if not isinstance(prompt, list) or not all(isinstance(t, int) for t in prompt):
            raise ValueError('Adapter expects token-ID prompts (list[int]).')
        model = payload.get('model') or self.model
        if model:
            payload['model'] = model
        self.remember_prompt(session_id, prompt, model=model)
        return payload, request_id, session_id, list(prompt)

    def mark_inflight(self, request_id: str, session_id: str, *, internal: bool = False) -> None:
        if internal:
            self._warming[request_id] = session_id
        else:
            self._inflight[request_id] = session_id

    def clear_inflight(self, request_id: str) -> None:
        self._inflight.pop(request_id, None)
        self._warming.pop(request_id, None)

    def forward_prepared(
        self,
        payload: dict[str, Any],
        request_id: str,
        session_id: str,
        prompt: list[int],
        *,
        internal: bool = False,
        track_inflight: bool = True,
    ) -> ForwardResult:
        if track_inflight:
            self.mark_inflight(request_id, session_id, internal=internal)
        headers = {
            'Content-Type': 'application/json',
            'X-Request-Id': request_id,
            'X-Session-ID': session_id,
        }
        request = urllib.request.Request(
            self.vllm_url,
            data=json.dumps(payload).encode(),
            method='POST',
            headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                reply = json.load(response)
        except urllib.error.HTTPError as exc:
            if track_inflight:
                self.clear_inflight(request_id)
            raise RuntimeError(f'vLLM HTTP {exc.code}: {exc.read().decode(errors="replace")}') from exc
        if track_inflight:
            self.clear_inflight(request_id)
        choices = reply.get('choices') or ()
        if choices:
            token_ids = choices[0].get('token_ids') or []
            if token_ids:
                state = self.sessions.setdefault(session_id, SessionPromptState())
                state.prompt_token_ids = list(prompt) + list(token_ids)
        return ForwardResult(reply, request_id, session_id, prompt, internal)

    def forward_completion(self, body: dict[str, Any], *, internal: bool = False) -> ForwardResult:
        payload, request_id, session_id, prompt = self.prepare_user_body(body)
        return self.forward_prepared(payload, request_id, session_id, prompt, internal=internal)

    def warm(
        self,
        session_id: str,
        *,
        max_tokens: int = 1,
        kv_transfer_params: dict[str, Any] | None = None,
        kv_hints: dict[str, Any] | None = None,
    ) -> ForwardResult:
        state = self.sessions.get(session_id)
        if state is None or not state.prompt_token_ids:
            raise ValueError(f'no prompt tokens cached for session {session_id}')
        body: dict[str, Any] = {
            'model': state.model or self.model,
            'prompt': list(state.prompt_token_ids),
            'max_tokens': max_tokens,
            'min_tokens': max_tokens,
            'ignore_eos': True,
            'temperature': 0.0,
            'return_token_ids': True,
            'user': session_id,
            'session_id': session_id,
        }
        if kv_transfer_params:
            body['kv_transfer_params'] = kv_transfer_params
        if kv_hints is not None:
            # Stock OpenAI server ignores this today; kept for Route B / future plumbing.
            body['kv_hints'] = kv_hints
        return self.forward_completion(body, internal=True)

    def abort(self, request_id: str) -> bool:
        """Best-effort abort. Requires VLLM_SERVER_DEV_MODE abort route or AsyncLLM."""
        if self.async_llm is not None and hasattr(self.async_llm, 'abort'):
            # Sync wrapper; real AsyncLLM.abort is async — caller should await separately.
            return False
        abort_url = self.vllm_url.rsplit('/v1/', 1)[0] + '/abort_requests'
        payload = json.dumps({'request_ids': [request_id]}).encode()
        request = urllib.request.Request(
            abort_url,
            data=payload,
            method='POST',
            headers={'Content-Type': 'application/json'},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response.read()
            return True
        except Exception:
            return False


def build_cpu_retain_hints(lease_id: str, ttl_s: float, *, message_id: str | None = None) -> dict[str, Any]:
    """KvHintsEnvelope JSON for new-vLLM cpu.retain (Route B / AsyncLLM.generate)."""
    ttl = max(0.0, min(float(ttl_s), 3600.0))
    return {
        'protocol_version': '0.1',
        'message_id': message_id or uuid.uuid4().hex,
        'actions': [{
            'action_id': uuid.uuid4().hex,
            'action_type': 'cpu.retain',
            'action_version': '1.0',
            'payload': {'lease_id': lease_id, 'ttl_s': ttl},
        }],
    }


def build_cpu_release_hints(lease_id: str, *, message_id: str | None = None) -> dict[str, Any]:
    return {
        'protocol_version': '0.1',
        'message_id': message_id or uuid.uuid4().hex,
        'actions': [{
            'action_id': uuid.uuid4().hex,
            'action_type': 'cpu.release',
            'action_version': '1.0',
            'payload': {'lease_id': lease_id},
        }],
    }
