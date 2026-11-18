"""K-hop extra-data protocols. Each version is kept byte-identical to the file its runs recorded and is
chosen by the version string in the run's config."""
from . import khop_extra_frozen_20261015, khop_extra_controls_20261016, khop_frozen_replay_20261016
from .khop_frozen_replay_20261016 import KEY, VERSION, make_replay

MODULES = {m.VERSION: m for m in (khop_extra_frozen_20261015, khop_extra_controls_20261016, khop_frozen_replay_20261016)}


def _module(cfg):
    version = cfg['protocol'][KEY].get('version')
    if version not in MODULES:
        raise ValueError('Unknown extra-data protocol')
    return MODULES[version]


def validate_config(cfg):
    return _module(cfg).validate_config(cfg)


def validate_parent(checkpoint, cfg):
    return _module(cfg).validate_parent(checkpoint, cfg)


def validate_optimizer_scales(optimizer, cfg):
    return _module(cfg).validate_optimizer_scales(optimizer, cfg)


def initialize_optimizer_scales(optimizer, cfg, initialize):
    # The two older versions predate this hook: their runs set no optimizer scales at this point.
    module = _module(cfg)
    if hasattr(module, 'initialize_optimizer_scales'):
        return module.initialize_optimizer_scales(optimizer, cfg, initialize)
