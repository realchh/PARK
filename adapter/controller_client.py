"""HTTP client for the PARK controller receiver (127.0.0.1:8765)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .contract import Action, ActionResult, EngineSnapshot, SessionEvent


class ControllerClient:
    """POST/GET the engine-adapter endpoints; decode returned Action lists."""

    def __init__(self, base_url: str = 'http://127.0.0.1:8765', timeout: float = 5.0):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            f'{self.base_url}{path}',
            data=data,
            method=method,
            headers={'Content-Type': 'application/json'} if data is not None else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors='replace')
            raise RuntimeError(f'controller {method} {path} -> {exc.code}: {detail}') from exc
        if not body:
            return {}
        return json.loads(body)

    @staticmethod
    def _actions(reply: dict[str, Any]) -> list[Action]:
        return [Action.from_json(item) for item in reply.get('actions', ())]

    def status(self) -> dict[str, Any]:
        return self._request('GET', '/status')

    def get_actions(self) -> list[Action]:
        return self._actions(self._request('GET', '/actions'))

    def post_engine_event(self, event: SessionEvent) -> list[Action]:
        return self._actions(self._request('POST', '/engine/events', event.to_json()))

    def post_snapshot(self, snapshot: EngineSnapshot) -> list[Action]:
        return self._actions(self._request('POST', '/engine/snapshot', snapshot.to_json()))

    def post_result(
        self,
        result: ActionResult,
        snapshot: EngineSnapshot | None = None,
    ) -> list[Action]:
        payload = result.to_json()
        if snapshot is not None:
            payload['snapshot'] = snapshot.to_json()
        return self._actions(self._request('POST', '/engine/results', payload))

    def post_pressure(
        self,
        tier: str,
        required_free_bytes: int,
        snapshot: EngineSnapshot | None = None,
        exclude_sessions: tuple[str, ...] = (),
    ) -> list[Action]:
        payload: dict[str, Any] = {
            'tier': tier,
            'required_free_bytes': required_free_bytes,
            'exclude_sessions': list(exclude_sessions),
        }
        if snapshot is not None:
            payload['snapshot'] = snapshot.to_json()
        return self._actions(self._request('POST', '/engine/pressure', payload))
