"""Export a LocalLM full-attention Transformer to Hugging Face LlamaForCausalLM, so deployed inference code
(HF transformers, vLLM) runs the same weights.

Mapping: tok_emb -> embed_tokens and the tied LM head; per block attn_norm -> input_layernorm, ffn_norm ->
post_attention_layernorm, qkv rows [q; k; v] -> q/k/v_proj, out -> o_proj, SwiGLU w1 / w3 / w2 -> gate / up /
down_proj; norm -> norm. RoPE (rotate_half over halves, cat(freqs, freqs), theta) and RMSNorm (eps 1e-6, no bias)
are Llama's. The attention multiplier m scales q.k; it is folded into q_proj, which is exact because RoPE is linear
in q, so Llama's 1/sqrt(head_dim) scale reproduces it.
"""
import torch


def llama_config(cfg):
    from transformers import LlamaConfig
    if cfg.attention_window or cfg.attention_mode != 'standard' or cfg.input_conv_width:
        raise ValueError('Llama export covers full-attention standard Transformers without an input convolution')
    return LlamaConfig(vocab_size=cfg.vocab_size, hidden_size=cfg.d_model, intermediate_size=cfg.d_ff,
                       num_hidden_layers=cfg.n_layers, num_attention_heads=cfg.n_heads, num_key_value_heads=cfg.n_heads,
                       head_dim=cfg.d_model // cfg.n_heads, max_position_embeddings=cfg.max_seq_len, rms_norm_eps=1e-6,
                       rope_theta=cfg.rope_theta, tie_word_embeddings=True, attention_bias=False, mlp_bias=False,
                       hidden_act='silu', attention_dropout=0.0)


def llama_state_dict(reader):
    cfg, d = reader.cfg, reader.cfg.d_model
    sd = {'model.embed_tokens.weight': reader.tok_emb.weight, 'lm_head.weight': reader.tok_emb.weight,
          'model.norm.weight': reader.norm.weight}
    for i, b in enumerate(reader.blocks):
        p = f'model.layers.{i}.'
        q, k, v = b.attn.qkv.weight.split(d)
        sd.update({p + 'input_layernorm.weight': b.attn_norm.weight, p + 'post_attention_layernorm.weight': b.ffn_norm.weight,
                   p + 'self_attn.q_proj.weight': q * cfg.attention_multiplier, p + 'self_attn.k_proj.weight': k,
                   p + 'self_attn.v_proj.weight': v, p + 'self_attn.o_proj.weight': b.attn.out.weight,
                   p + 'mlp.gate_proj.weight': b.ffn.w1.weight, p + 'mlp.up_proj.weight': b.ffn.w3.weight,
                   p + 'mlp.down_proj.weight': b.ffn.w2.weight})
    return {k: v.detach().clone() for k, v in sd.items()}


def to_llama(model, *, dtype=torch.float32, attn_implementation='sdpa'):
    """A LlamaForCausalLM with the LocalLM Transformer's weights, strictly loaded, in eval mode."""
    from transformers import LlamaForCausalLM
    if model.architecture != 'transformer':
        raise ValueError('Llama export covers LocalLM Transformers')
    config = llama_config(model.reader.cfg); config._attn_implementation = attn_implementation
    hf = LlamaForCausalLM(config)
    hf.load_state_dict(llama_state_dict(model.reader), strict=True)
    return hf.to(dtype).eval()
