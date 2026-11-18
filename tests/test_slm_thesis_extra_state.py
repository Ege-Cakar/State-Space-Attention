"""A checkpoint/model extra-state mismatch must name the differing leaves, not just refuse."""
import pytest
from torch import nn

from needle_task.slm.thesis_benchmark_models import LaLTEEvaluation, mismatch


def test_mismatch_lists_leaf_paths_including_absent_keys():
    saved = dict(model=dict(config=dict(attn=dict(window=255, receptive_margin=7))), precision=None)
    current = dict(model=dict(config=dict(attn=dict(window=255))), precision=dict(policy='x'))
    assert mismatch(saved, current) == [
        "extra_state.model.config.attn.receptive_margin: checkpoint 7 != model '<absent>'",
        "extra_state.precision: checkpoint None != model {'policy': 'x'}"]
    assert mismatch(saved, saved) == []


def test_lalte_wrapper_reports_which_leaf_differs():
    baseline = nn.Module(); baseline.manifest = dict(config=dict(attn=dict(window=255)))
    wrapper = LaLTEEvaluation(baseline)
    wrapper.set_extra_state(wrapper.get_extra_state())
    saved = wrapper.get_extra_state(); saved['model'] = dict(config=dict(attn=dict(window=255, receptive_margin=7)))
    with pytest.raises(RuntimeError, match=r'laLTE benchmark configuration differs from checkpoint: '
                                           r'extra_state\.model\.config\.attn\.receptive_margin: checkpoint 7'):
        wrapper.set_extra_state(saved)
