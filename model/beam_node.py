from dataclasses import dataclass, field


@dataclass
class BeamNode:
    token_id: int
    log_prob: float
    hidden_state: tuple = field(repr=False, default=None)
    parent: object = field(repr=False, default=None)

    @property
    def tokens(self):
        if self.parent is None:
            return [self.token_id]
        return self.parent.tokens + [self.token_id]