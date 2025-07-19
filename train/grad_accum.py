import torch


def accumulate_gradient(model, batch, criterion, accumulation_steps, keep=False):
    logits = model(batch["src"], batch["decoder_input"])
    loss = criterion(logits[:, :-1], batch["tgt"]) / accumulation_steps
    loss.backward()
    if keep:
        model.zero_grad(set_to_none=True)
    return loss.item() * accumulation_steps


def step_accumulated(optimizer, model, accumulation_steps):
    import torch.nn.utils as utils
    utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    model.zero_grad(set_to_none=True)