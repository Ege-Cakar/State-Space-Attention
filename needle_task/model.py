from .transformer import TransformerConfig, TransformerLM


def build_model(
    *,
    vocab_size: int,
    pad_id: int,
    max_seq_len: int = 1024,
    n_layers: int = 12,
    d_model: int = 768,
    n_heads: int = 12,
    d_ff: int = 2560,
    dropout: float = 0.1,
    rope_theta: float = 10_000.0,
    attention_mode: str = 'standard',
    attention_multiplier: float = 1.0,
    input_conv_width: int = 0,
    **_ignored,
):
    del pad_id
    return TransformerLM(
        TransformerConfig(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            rope_theta=rope_theta,
            attention_mode=attention_mode,
            attention_multiplier=attention_multiplier,
            input_conv_width=input_conv_width,
        )
    )
