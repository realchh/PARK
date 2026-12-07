"""The replay's original hand-set PARK heuristic, expressed as pure functions.

Costs are milliseconds; occupancy is MiB; timestamps and horizons are seconds.
These probabilities are modelling assumptions, not fitted estimates.
"""
from dataclasses import dataclass
import math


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

    def __post_init__(self):
        for name, value in vars(self).items():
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

    def holding_cost(self, size_mib):
        return self.config.holding_price * size_mib * self.config.horizon_s

    def should_prefetch(self, state, signal_at, now, restore_ms, size_mib):
        return (self.probability(state, signal_at, now) * restore_ms >
                self.config.transfer_penalty * restore_ms + self.holding_cost(size_mib))

    def should_demote(self, state, signal_at, now, restore_ms, size_mib):
        return (state == 'away' or self.probability(state, signal_at, now) * restore_ms
                < self.holding_cost(size_mib))
