"""Normalize Aima's current emitter envelope without changing its producer.

The sender schedules real delivery; by default timestamp is controller receipt
time, not the unrelated trace clock or sender's wall clock. A configured context
resolver may map (session_id, trace_time) to a causally known context version.
"""
import math
import time

from .types import SessionEvent, identifier, natural


CATEGORIES = {'typing': 'activity', 'away': 'activity', 'awaiting': 'lifecycle',
              'agent_tool': 'lifecycle', 'closed': 'lifecycle'}


class EmitterAdapter:
    def __init__(self, run_id, clock=time.monotonic, context_at=None):
        identifier(run_id)
        self.stream_id = 'emitter:' + run_id
        self.clock = clock
        # Version zero is a documented fixed-context compatibility mode, not a
        # guess at whichever context happens to be newest at receipt time.
        self.context_at = context_at or (lambda session_id, trace_time: 0)

    def event(self, payload):
        required = {'seq', 'session_id', 'kind', 'category', 'trace_time'}
        if not isinstance(payload, dict) or not required <= payload.keys():
            raise ValueError('Incomplete emitter envelope.')
        if payload.keys() - (required | {'sent_at'}):
            raise ValueError('Unexpected emitter fields; truth labels and token counters are not policy inputs.')
        if payload['kind'] not in CATEGORIES or payload['category'] != CATEGORIES[payload['kind']]:
            raise ValueError('Emitter kind/category mismatch.')
        natural(payload['seq'], 'seq')
        identifier(payload['session_id'])
        for name in ('trace_time', 'sent_at'):
            if name not in payload:
                continue
            value = payload[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid {name}.')
        version = self.context_at(payload['session_id'], payload['trace_time'])
        return SessionEvent(payload['session_id'], version, payload['seq'], self.clock(),
                            payload['kind'], self.stream_id)
