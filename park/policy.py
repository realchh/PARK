"""The replay's original hand-set PARK heuristic, expressed as pure functions.

Costs are milliseconds; occupancy is MiB; timestamps and horizons are seconds.
These probabilities are modelling assumptions, not fitted estimates.
"""
from dataclasses import dataclass
import math


TRIAGE_RULES = ('latest', 'priority', 'combine', 'tool_loop')
REQUEST_KINDS = frozenset({'request', 'request_started', 'request_finished', 'reset'})
# Under 'priority', these (activity, lifecycle) pairs pick a channel whichever arrived last.
PRIORITY = {('typing', 'awaiting'): 'activity',     # The user is answering the agent's question.
            ('away', 'awaiting'): 'activity',       # The question waits for a user who has left.
            ('away', 'agent_tool'): 'lifecycle'}    # The agent's next request does not need the user.


@dataclass(frozen=True)
class HeuristicConfig:
    holding_price: float = .0005
    horizon_s: float = 30.
    decay_s: float = 180.
    transfer_penalty: float = .18
    idle_s: float = 8.
    typing_probability: float = .9
    away_probability: float = .03
    awaiting_probability: float = .28
    tool_probability: float = .7
    idle_probability: float = .13
    triage: str = 'latest'

    def __post_init__(self):
        if self.triage not in TRIAGE_RULES:
            raise ValueError(f'Unknown triage rule: {self.triage}')
        for name, value in vars(self).items():
            if name == 'triage':
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid heuristic parameter: {name}')
        if self.horizon_s <= 0 or self.decay_s <= 0:
            raise ValueError('Horizon and decay must be positive.')
        if any(value > 1 for name, value in vars(self).items() if name.endswith('_probability')):
            raise ValueError('Probabilities must be between zero and one.')


class ParkHeuristic:
    def __init__(self, config=None):
        self.config = config or HeuristicConfig()

    def probability(self, state, signal_at, now):
        c = self.config
        p = {'typing': c.typing_probability, 'away': c.away_probability,
             'awaiting': c.awaiting_probability, 'agent_tool': c.tool_probability,
             'idle': c.idle_probability}.get(state, c.idle_probability)
        return p * math.exp(-max(0., now - signal_at) / c.decay_s)

    def triage(self, activity, activity_at, lifecycle, lifecycle_at, now):
        """Resolve the activity and lifecycle channels into the (state, signal time) the policy acts on.

        'latest' keeps the newest signal. A newer request or close always wins: a request
        consumes earlier activity and a close is terminal. 'priority' overrides the newest
        signal for the pairs in PRIORITY. 'combine' keeps the higher decayed probability.
        'tool_loop' resolves like 'latest'; callers record a request that answers a tool
        call as agent_tool (see tool_round).
        """
        states = {'activity': (activity, activity_at),
                  'lifecycle': ('idle' if lifecycle in REQUEST_KINDS else lifecycle, lifecycle_at)}
        winner = 'activity' if activity_at > lifecycle_at else 'lifecycle'
        terminal = lifecycle in REQUEST_KINDS or lifecycle == 'closed'
        if self.config.triage in ('latest', 'tool_loop') or (terminal and lifecycle_at >= activity_at):
            return states[winner]
        if self.config.triage == 'priority':
            winner = PRIORITY.get((activity, lifecycle), winner)
        else:
            winner = max(states, key=lambda k: (self.probability(*states[k], now), states[k][1]))
        return states[winner]

    def tool_round(self, lifecycle, kind):
        """Under 'tool_loop', a request after agent_tool answers the tool call and leaves the agent mid-loop."""
        if self.config.triage == 'tool_loop' and lifecycle == 'agent_tool' and kind in REQUEST_KINDS - {'reset'}:
            return 'agent_tool'
        return kind

    def holding_cost(self, size_mib):
        return self.config.holding_price * size_mib * self.config.horizon_s

    def should_prefetch(self, state, signal_at, now, restore_ms, size_mib):
        return (self.probability(state, signal_at, now) * restore_ms >
                self.config.transfer_penalty * restore_ms + self.holding_cost(size_mib))

    def should_demote(self, state, signal_at, now, restore_ms, size_mib):
        return (state == 'away' or self.probability(state, signal_at, now) * restore_ms
                < self.holding_cost(size_mib))
