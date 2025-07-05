def transfer_encoder_state(encoder_state):
    h, c = encoder_state
    return h.contiguous(), c.contiguous()