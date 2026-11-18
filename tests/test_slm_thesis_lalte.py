"""CPU contract tests on third_party/lalte, or on the checkout LALTE_SOURCE_ROOT names."""
import importlib
import ast
import copy
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Optional

import pytest
import torch
from torch import nn


def api():
    assert importlib.util.find_spec('needle_task.slm.thesis_lalte'), 'laLTE adapter is not implemented'
    return importlib.import_module('needle_task.slm.thesis_lalte')


@pytest.fixture
def source():
    return os.environ.get('LALTE_SOURCE_ROOT', str(Path(__file__).resolve().parents[1] / 'third_party/lalte'))


def test_source_gate_rejects_non_repository(tmp_path):
    with pytest.raises(RuntimeError, match='checkout'):
        api().verify_source(tmp_path)


def test_published_config_is_exact_and_caller_cannot_mutate_next_load(source):
    mod = api()
    small = mod.published_config(source, scale='0.4B')
    large = mod.published_config(source, scale='1.4B')
    assert (small['hidden_size'], large['hidden_size']) == (1024, 2048)
    assert small['attn']['layers'] == list(range(1, 24, 2))
    assert (small['tie_word_embeddings'], large['tie_word_embeddings']) == (True, False)
    assert small['attn']['window_size'] == 768
    assert large['attn']['num_kv_heads'] == 8
    small['attn']['layers'].clear()
    assert len(mod.published_config(source, scale='0.4B')['attn']['layers']) == 12
    with pytest.raises(ValueError):
        mod.published_config(source, scale='125M')


class Output(SimpleNamespace):
    def __getitem__(self, index):
        assert index == -1
        return self.stat


def tiny_reader(config):
    reader = nn.Module()
    reader.config = SimpleNamespace(attn=dict(config['attn']))
    reader.config.attn.update(layers=[1], num_kv_heads=2, buffer_size=4)
    reader.model = nn.Module()
    reader.model.use_lte = True
    reader.model.router = nn.Linear(1, 1)
    reader.model.register_buffer('l1_lambda', torch.zeros(1, 2))
    reader.model.register_buffer('num_kept', torch.zeros(1, 2))
    return reader


def test_released_loss_gradient_and_controller_resume(source):
    pytest.importorskip('einops')  # upstream training helpers; not in the pinned environment
    mod = api()
    reader = tiny_reader(mod.published_config(source, scale='0.4B'))
    helpers = mod.load_training_helpers(source)
    session = mod.LaLTETraining(reader, helpers, sequence_length=16, completed_steps=31)
    reader.model.num_kept.fill_(10.)
    reader.model.l1_lambda.fill_(.25)
    session.begin_step()
    scores = torch.tensor([[[.2, -.1], [.4, .3]]], requires_grad=True)
    output = Output(loss=torch.tensor(2., requires_grad=True), stat=(
        {1: (scores > 0).float().mean(1)}, {1: scores > 0}, {1: scores}))
    session.add_loss(output)
    torch.testing.assert_close(output.loss, torch.tensor(2.05625))
    output.loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[[.0625, 0.], [.0625, .0625]]]))
    flags = SimpleNamespace(dp_replicate_enabled=False, dp_shard_enabled=False, cp_enabled=False)
    session.finish_step(parallel_dims=flags, world_mesh=None)
    torch.testing.assert_close(reader.model.num_kept, torch.tensor([[154/17, 152/17]]))
    torch.testing.assert_close(reader.model.l1_lambda, torch.full((1, 2), 1e-9))
    # Controller tensors live in the model checkpoint; wrapper state only records loop position.
    state = session.state_dict()
    saved = reader.state_dict()
    resumed = tiny_reader(mod.published_config(source, scale='0.4B'))
    resumed.load_state_dict(saved)
    next_session = mod.LaLTETraining(resumed, helpers, **state)
    torch.testing.assert_close(resumed.model.num_kept, reader.model.num_kept)
    torch.testing.assert_close(resumed.model.l1_lambda, reader.model.l1_lambda)
    assert next_session.begin_step() == 33
    with pytest.raises(RuntimeError):
        next_session.state_dict()


def test_training_warmup_and_step_order_are_explicit(source):
    pytest.importorskip('einops')  # upstream training helpers; not in the pinned environment
    mod = api()
    reader = tiny_reader(mod.published_config(source, scale='0.4B'))
    session = mod.LaLTETraining(reader, mod.load_training_helpers(source),
                               sequence_length=4096, completed_steps=0)
    assert not reader.model.router.enabled
    assert not reader.model.router.weight.requires_grad
    torch.testing.assert_close(reader.model.num_kept, torch.full((1, 2), 4096.))
    assert session.begin_step() == 1
    assert reader.model.router.enabled and reader.model.router.weight.requires_grad
    with pytest.raises(RuntimeError):
        session.begin_step()
    with pytest.raises(RuntimeError):
        session.finish_step(parallel_dims=None, world_mesh=None)


def test_foreign_fla_package_is_rejected_before_model_loading(source, monkeypatch, tmp_path):
    import sys
    monkeypatch.setitem(sys.modules, 'fla', SimpleNamespace(__file__=str(tmp_path / 'fla/__init__.py')))
    with pytest.raises(RuntimeError, match='different fla'):
        api().load_model_classes(source)


def test_source_gate_rejects_modified_and_untracked_backend_code(source, tmp_path):
    checkout = tmp_path / 'upstream'
    shutil.copytree(source, checkout, ignore=shutil.ignore_patterns('__pycache__'))
    assert api().verify_source(checkout) == checkout
    extra = checkout / 'fla' / 'unexpected.py'
    extra.write_text('raise RuntimeError("wrong backend")\n')
    with pytest.raises(RuntimeError, match='changed'):
        api().verify_source(checkout)
    extra.unlink()
    config = checkout / 'configs/gated_delta_net_lte_0.4B.json'
    config.write_text('{}')
    with pytest.raises(RuntimeError, match='changed'):
        api().published_config(checkout, scale='0.4B')


def test_vendored_source_is_upstream_plus_the_short_training_patch(tmp_path):
    mod = api()
    vendored = Path(__file__).resolve().parents[1] / 'third_party/lalte'
    assert mod.source_identity(vendored) == ('2bc36cd651e21e23bf2ae23f0c8117cfda63226d',
                                             'explicit_scaled_lalte_short_train_patch')
    upstream = tmp_path / 'upstream'
    shutil.copytree(vendored, upstream, ignore=shutil.ignore_patterns('__pycache__'))
    layer = upstream / 'fla/layers/gated_deltanet.py'
    patched = "mode = self.mode if self.training else ('fused_recurrent' if q_len <= 64 else self.mode)"
    layer.write_text(layer.read_text().replace(patched, "mode = 'fused_recurrent' if q_len <= 64 else self.mode"))
    assert mod.source_identity(upstream) == (mod.LALTE_COMMIT, 'explicit_scaled_lalte')

def test_original_cpu_eviction_helper_counts_sinks_in_capacity(source):
    # Execute the actual pure torch function, excluding its CUDA-oriented module imports
    # and compile decorator. Production always delegates to the original full backend.
    root = api().verify_source(source)
    path = root / 'fla/ops/lte/utils.py'
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name == 'naive_enforce_buffer_size']
    nodes[0].decorator_list = []
    namespace = dict(torch=torch, Optional=Optional)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    scores = torch.arange(10.).view(1, 10, 1)
    selected = torch.ones_like(scores, dtype=torch.bool)
    keep = namespace['naive_enforce_buffer_size'](scores, selected, 3, 2, 1)
    assert keep[0, :, 0].nonzero().flatten().tolist() == [0, 5, 6, 7, 8, 9]


def scaling_kwargs():
    # A tiny explicit test geometry, not an experimental preset.
    return dict(hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                num_heads=2, head_dim=16, expand_v=1, attention_heads=4,
                attention_kv_heads=2, vocab_size=19, pad_token_id=0,
                bos_token_id=1, eos_token_id=2, max_position_embeddings=64,
                window_size=16, buffer_size=8, sink_size=2, tie_word_embeddings=True)


def test_scaled_config_keeps_original_non_size_choices_and_alternation(source):
    mod = api()
    scaling = mod.LaLTEScaling(**scaling_kwargs())
    config = mod.scaled_config(source, scale='0.4B', scaling=scaling)
    assert config['attn']['layers'] == [1, 3]
    assert config['attn']['num_heads'] == 4 and config['attn']['num_kv_heads'] == 2
    original = mod.published_config(source, scale='0.4B')
    expected = dict(original)
    expected.update({k: v for k, v in scaling_kwargs().items()
                     if k not in ('attention_heads', 'attention_kv_heads', 'window_size', 'buffer_size', 'sink_size')})
    expected['attn'] = dict(original['attn'], layers=[1, 3], num_heads=4, num_kv_heads=2,
                            window_size=16, buffer_size=8, sink_size=2)
    assert config == expected
    assert mod.published_config(source, scale='0.4B') == original
    # No implicit small configuration, and no way to choose an alternate topology.
    with pytest.raises(TypeError):
        mod.LaLTEScaling(hidden_size=32)
    with pytest.raises(TypeError):
        mod.LaLTEScaling(**scaling_kwargs(), attention_layers=(0, 3))


@pytest.mark.parametrize('changes', [dict(num_hidden_layers=3), dict(hidden_size=33),
    dict(attention_kv_heads=3), dict(hidden_size=8), dict(expand_v=1.03),
    dict(window_size=10), dict(buffer_size=1), dict(sink_size=-1),
    dict(eos_token_id=19), dict(vocab_size=True), dict(tie_word_embeddings=1)])
def test_scaled_config_rejects_incompatible_geometry(changes):
    values = scaling_kwargs() | changes
    with pytest.raises(ValueError):
        api().LaLTEScaling(**values)


def test_caller_answer_mask_loss_preserves_all_mature_router_gradients(source):
    pytest.importorskip('einops')  # upstream training helpers; not in the pinned environment
    from needle_task import train
    train.load_torch()
    mod = api()
    reader = tiny_reader(mod.published_config(source, scale='0.4B'))
    session = mod.LaLTETraining(reader, mod.load_training_helpers(source),
                               sequence_length=8, completed_steps=31)
    reader.model.l1_lambda.fill_(.4)
    reader.model.num_kept.fill_(8.)
    session.begin_step()
    for index in range(2):
        logits = torch.zeros(1, 8, 3, requires_grad=True)
        targets = torch.tensor([[0, 1, 2, 1, 0, 2, 0, 1]])
        mask = torch.zeros_like(targets, dtype=torch.bool)
        mask[:, 7-index] = True
        task = train.causal_answer_loss(logits, targets, mask)
        scores = torch.full((1, 2, 2), .5 + index, requires_grad=True)
        output = Output(loss=None, stat=({1: torch.ones(1, 2)}, {1: scores > 0}, {1: scores}))
        loss = session.add_loss(output, task_loss=task)
        torch.testing.assert_close(loss, task + .4 * scores.mean())
        (loss / 2).backward()
        assert logits.grad.abs().sum(-1).nonzero().tolist() == [[0, 6-index]]
        torch.testing.assert_close(scores.grad, torch.full_like(scores, .05))
    assert len(session.pending['all_l1_losses']) == 2
    flags = SimpleNamespace(dp_replicate_enabled=False, dp_shard_enabled=False, cp_enabled=False)
    session.finish_step(parallel_dims=flags, world_mesh=None)
    torch.testing.assert_close(reader.model.num_kept, torch.full((1, 2), 8 * 15/17 + 2 * 2/17))
    assert session.state_dict() == dict(sequence_length=8, completed_steps=32)


def test_task_loss_rejects_ambiguous_or_nonscalar_inputs(source):
    pytest.importorskip('einops')  # upstream training helpers; not in the pinned environment
    mod = api()
    reader = tiny_reader(mod.published_config(source, scale='0.4B'))
    session = mod.LaLTETraining(reader, mod.load_training_helpers(source),
                               sequence_length=8, completed_steps=1)
    session.begin_step()
    for loss in (2., torch.ones(2, requires_grad=True), torch.tensor(2.)):
        with pytest.raises(ValueError, match='scalar.*differentiable'):
            session.add_loss(Output(loss=None), task_loss=loss)
    with pytest.raises(ValueError, match='labels=None'):
        session.add_loss(Output(loss=torch.tensor(2., requires_grad=True)),
                         task_loss=torch.tensor(3., requires_grad=True))
    assert not session.pending['all_l1_losses']


def test_scaled_factory_delegates_config_and_records_manifest(source, monkeypatch):
    # Test factory plumbing, not native model/CUDA execution.
    mod = api()
    class Config(SimpleNamespace):
        pass
    class Model(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
    monkeypatch.setattr(mod, 'load_model_classes', lambda root: (Config, Model))
    scaling = mod.LaLTEScaling(**scaling_kwargs())
    model = mod.LaLTEBaseline.from_scaled(source, scale='1.4B', scaling=scaling)
    assert model.reader.config.hidden_size == 32
    assert model.manifest['attention_layers'] == [1, 3]
    assert model.manifest['scaling'] == scaling_kwargs()
    assert (model.manifest['source_commit'], model.manifest['adaptation']) == mod.source_identity(Path(source).resolve())
    assert model.manifest['config'] == mod.scaled_config(source, scale='1.4B', scaling=scaling)
    assert dict(model.named_children()) == {'reader': model.reader}


def test_accumulated_task_loss_and_resume_match_direct_original_helpers(source):
    pytest.importorskip('einops')  # upstream training helpers; not in the pinned environment
    import copy
    mod = api()
    helpers = mod.load_training_helpers(source)
    reader = tiny_reader(mod.published_config(source, scale='0.4B'))
    session = mod.LaLTETraining(reader, helpers, sequence_length=8, completed_steps=31)
    reader.model.l1_lambda.fill_(.2)
    reader.model.num_kept.fill_(10.)
    direct = copy.deepcopy(reader)
    state = SimpleNamespace(step=32)
    expected_pending = helpers.prepare_lte_step(direct, state, session.logger)
    session.begin_step()
    for values in ([[[.1, -.2], [.3, .4]]], [[[-.1, .2], [-.3, .4]]]):
        scores = torch.tensor(values, requires_grad=True)
        expected_scores = scores.detach().clone().requires_grad_()
        def output(score, loss):
            return Output(loss=loss, stat=({1: (score > 0).float().mean(1)},
                                          {1: score > 0}, {1: score}))
        actual = output(scores, None)
        expected = output(expected_scores, torch.tensor(3., requires_grad=True))
        combined = session.add_loss(actual, task_loss=torch.tensor(3., requires_grad=True))
        length = helpers.apply_lte_loss(expected, expected_pending)
        (combined / 2).backward()
        (expected.loss / 2).backward()
        torch.testing.assert_close(combined, expected.loss)
        torch.testing.assert_close(scores.grad, expected_scores.grad)
    flags = SimpleNamespace(dp_replicate_enabled=False, dp_shard_enabled=False, cp_enabled=False)
    session.finish_step(parallel_dims=flags, world_mesh=None)
    helpers.update_lte_lambda(direct, state, expected_pending, length, flags, None, session.logger)
    for key, value in reader.state_dict().items():
        torch.testing.assert_close(value, direct.state_dict()[key])
    resumed = copy.deepcopy(reader)
    restored = mod.LaLTETraining(resumed, helpers, **session.state_dict())
    assert restored.begin_step() == session.begin_step() == 33
    torch.testing.assert_close(restored.pending['l1_lambda'], session.pending['l1_lambda'])


def test_manifest_is_a_snapshot_not_the_live_upstream_config(source, monkeypatch):
    """Upstream writes receptive_margin into config.attn on the first forward; a resumed run
    compares the checkpoint manifest with a model that has not run yet."""
    mod = api()
    class Config(SimpleNamespace):
        pass
    class Model(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
        def forward(self):
            self.config.attn['receptive_margin'] = 7
    monkeypatch.setattr(mod, 'load_model_classes', lambda root: (Config, Model))
    model = mod.LaLTEBaseline.from_scaled(source, scale='1.4B', scaling=mod.LaLTEScaling(**scaling_kwargs()))
    before = copy.deepcopy(model.manifest)
    model.reader()
    assert model.reader.config.attn['receptive_margin'] == 7 and model.manifest == before
