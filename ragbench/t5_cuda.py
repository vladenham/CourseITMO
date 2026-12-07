import torch
from transformers import DynamicCache, EncoderDecoderCache, StaticCache


@torch.inference_mode()
def greedy_decode(model, batch, limit: int) -> torch.Tensor:
    device = batch["input_ids"].device
    dtype = model.dtype
    input_mask = batch["attention_mask"]
    encoder = model.encoder(**batch, return_dict=True)
    cache = EncoderDecoderCache(
        StaticCache(model.config, max_cache_len=limit), DynamicCache(config=model.config),
    )
    count = batch["input_ids"].shape[0]
    token = torch.full((count, 1), model.config.decoder_start_token_id, device=device, dtype=torch.long)
    position = torch.zeros((), device=device, dtype=torch.long)
    key_positions = torch.arange(limit, device=device).view(1, 1, 1, limit)
    finished = torch.zeros_like(token, dtype=torch.bool)
    pad = torch.full_like(token, model.config.pad_token_id)
    mask_value = torch.finfo(dtype).min
    encoder_mask = (1 - input_mask[:, None, None, :].to(dtype)) * mask_value

    def step() -> None:
        causal_mask = (key_positions > position).to(dtype) * mask_value
        logits = model(
            attention_mask=encoder_mask, encoder_outputs=encoder,
            decoder_input_ids=token, decoder_attention_mask=causal_mask,
            past_key_values=cache, use_cache=True, return_dict=True,
        ).logits[:, -1]
        predicted = logits.argmax(dim=-1, keepdim=True)
        token.copy_(torch.where(finished, pad, predicted))
        finished.logical_or_(token == model.config.eos_token_id)
        position.add_(1)

    outputs = torch.empty((count, limit), device=device, dtype=torch.long)
    current_stream = torch.cuda.current_stream(device)
    warm_stream = torch.cuda.Stream(device=device)
    warm_stream.wait_stream(current_stream)
    warm_steps = min(2, limit)
    with torch.cuda.stream(warm_stream):
        for i in range(warm_steps):
            step()
            outputs[:, i:i + 1].copy_(token)
    current_stream.wait_stream(warm_stream)
    if limit <= warm_steps or bool(finished.all()):
        return outputs[:, :warm_steps]

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for i in range(warm_steps, limit):
        graph.replay()
        outputs[:, i:i + 1].copy_(token)
        if i % 8 == 7 and bool(finished.all()):
            break
    current_stream.synchronize()
    return outputs[:, :i + 1]
