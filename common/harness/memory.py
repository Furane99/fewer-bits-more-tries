"""How much GPU memory a configuration needs, worked out from the model's shape.

Two parts matter:
    weights   what you load once (see weights_gb from load() or run())
    KV cache  what each sequence keeps while it is being generated. It grows with the length of
              the text and with the number of sequences you generate at the same time.

KV cache bytes = 2 (keys and values) x layers x KV heads x head size x tokens x sequences x bytes
"""


def model_shape(model):
    """Layers, KV heads and head size, read from the model's config on Hugging Face."""
    from transformers import AutoConfig
    from .models import repo_of
    cfg = AutoConfig.from_pretrained(repo_of(model))
    head = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return {"layers": cfg.num_hidden_layers, "kv_heads": cfg.num_key_value_heads, "head_dim": head}


def kv_cache_gb(shape, tokens, sequences=1, bytes_per_value=2):
    """KV cache for `sequences` sequences of `tokens` tokens each (prompt + answer), in GB."""
    per_token = 2 * shape["layers"] * shape["kv_heads"] * shape["head_dim"] * bytes_per_value
    return per_token * tokens * sequences / 1e9


def budget_gb(weights_gb, shape, tokens, sequences=1):
    """Weights plus KV cache. Activations and framework overhead come on top; on a T4 budget
    about 0.5 to 1 GB for them."""
    return weights_gb + kv_cache_gb(shape, tokens, sequences)
