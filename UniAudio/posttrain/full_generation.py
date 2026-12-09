"""Explicit native UniAudio generation-only trainable scope."""


TRAINABLE = ("audio_generation_expert", "projection", "decoder", "audio_head")


def configure_scope(model):
    train = {module: {} for module in TRAINABLE}
    frozen = {}
    for name, param in model.named_parameters():
        module = name.partition(".")[0]
        selected = module in train
        param.requires_grad_(selected)
        (train[module] if selected else frozen)[name] = param
    if any(not group for group in train.values()):
        raise ValueError("The native model does not expose all four generation groups")
    return train, frozen


def optimizer_groups(train):
    if tuple(train) != TRAINABLE:
        raise ValueError("Unexpected optimizer groups")
    return [{"name": module, "params": list(group.values())} for module, group in train.items()]
