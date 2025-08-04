from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Hypothesis:
    tokens: list = field(default_factory=list)
    log_prob: float = 0.0
    state: Optional[tuple] = field(repr=False, default=None)
    states: Optional[list] = field(repr=False, default=None)

    def extend(self, token_id, token_log_prob, state, states=None):
        return Hypothesis(
            tokens=self.tokens + [token_id],
            log_prob=self.log_prob + token_log_prob,
            state=state,
            states=states,
        )