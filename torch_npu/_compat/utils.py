import inspect


# COMPAT(>= 2.12): _ConfigEntry.__init__ gained a required `name` parameter.
# Always pass `name=` at call sites; this wrapper drops it for older versions.
# Detection uses inspect.signature so we don't need to track the exact upstream
# release that introduced the change.
# CAN REMOVE when MIN_SUPPORTED >= the version that always has `name`.
def make_config_entry(config, *, name: str):
    from torch.utils._config_module import _ConfigEntry
    if "name" in inspect.signature(_ConfigEntry.__init__).parameters:
        return _ConfigEntry(config, name=name)
    return _ConfigEntry(config)  # type: ignore[call-arg]
