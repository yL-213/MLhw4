from transformers import LlamaConfig, AutoModelForCausalLM


def build_model(
    num_classes: int,
    hidden_size: int = 256,
    num_hidden_layers: int = 4,
    num_attention_heads: int = 4,
):
    config = LlamaConfig(
        vocab_size=num_classes,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 4,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_attention_heads,
        max_position_embeddings=400,
        rms_norm_eps=1e-5,
        initializer_range=0.02,
        use_cache=True,
        pad_token_id=None,
        eos_token_id=None,
    )
    model = AutoModelForCausalLM.from_config(config)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: Llama")
    print(f"  hidden_size:          {hidden_size}")
    print(f"  num_hidden_layers:    {num_hidden_layers}")
    print(f"  num_attention_heads:  {num_attention_heads}")
    print(f"  Trainable parameters: {trainable_params:,}")
    return model, config