from dataclasses import dataclass, field


@dataclass
class Hypothesis:
    tokens: list = field(default_factory=list)
    log_prob: float = 0.0
    state: tuple = field(repr=False, default=None)

    def extend(self, token_id, token_log_prob, state):
        return Hypothesis(
            tokens=self.tokens + [token_id],
            log_prob=self.log_prob + token_log_prob,
            state=state,
        )