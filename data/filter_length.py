def filter_by_length(pairs, max_len):
    return [p for p in pairs if len(p.src_tokens) <= max_len and len(p.tgt_tokens) <= max_len]