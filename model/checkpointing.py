import torch.utils.checkpoint as checkpoint


class CheckpointedEncoder:
    def __init__(self, encoder):
        self.encoder = encoder

    def __call__(self, input_ids):
        return checkpoint.checkpoint(self.encoder, input_ids, use_reentrant=False)