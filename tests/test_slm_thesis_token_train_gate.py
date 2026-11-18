"""token_train accepts the shared thesis benchmark flags and gates task stages on validation."""
import inspect

from experiments import token_train


def test_shared_thesis_flags_parse_and_default_to_the_legacy_gate():
    a = token_train.parse_args(['--stage-gate-source', 'validation', '--attention-control', 'standard'])
    assert a.stage_gate_source == 'validation' and a.attention_control == 'standard'
    assert token_train.parse_args([]).stage_gate_source == 'legacy'


def test_validation_gate_source_bypasses_the_retention_probe():
    source = inspect.getsource(token_train.main)
    assert 'args.curriculum_evict or args.stage_gate_source == "validation"' in source
