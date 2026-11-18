"""New evaluation commands declare policy while legacy plans remain readable."""
import json
import shlex

import pytest

from needle_task.slm.data import write_corpus
from needle_task.slm.posttrain import build_posttraining, verify_plan
from needle_task.slm.posttrain_operations import evaluation_argv, validate_result
from needle_task.slm.suite import build_suite, validate_evaluations
from test_slm_posttrain import spec
from test_slm_suite import test_full_suite_has_four_pretrains_and_independent_family_initializations as build_fixture_suite


@pytest.mark.parametrize('strategy', [None, 'auto', 'full_prefix_recompute', 'cached_verified'])
def test_posttraining_and_operations_commands(spec, tmp_path, strategy):
    evaluations = spec['runs'][0]['evaluations']
    if strategy is not None:
        for ev in evaluations:
            ev['generation_strategy'] = strategy
    write_corpus(tmp_path/'test-data', [list(range(32))], vocab_size=32,
        provenance={'split':'test','tokenizer':dict(name='fixture',revision='v1',vocab_size=32)})
    evaluations.append(dict(kind='loss', protocol={'split':'test'},
        corpus=str(tmp_path/'test-data'), batch_rows=1, context=8))
    row = build_posttraining(spec, tmp_path/'plan')[0]
    for ev in row['evaluations']:
        for args in (ev['argv'], evaluation_argv(row, ev, 'parent', 5, 'out.json')):
            if ev['spec']['kind']=='loss':
                assert '--generation-strategy' not in args
            else:
                assert args.count('--generation-strategy')==1
                assert args[args.index('--generation-strategy')+1]==(strategy or 'full_prefix_recompute')
    verify_plan(tmp_path/'plan/manifest.json')


def test_suite_commands(tmp_path):
    build_fixture_suite(tmp_path)
    manifest = json.loads((tmp_path/'generated/manifest.json').read_text())
    spec = manifest['spec']
    spec['pretrain_evaluations'][0]['generation_strategy'] = 'full_prefix_recompute'
    for row in build_suite(spec, tmp_path/'explicit'):
        for ev,command in zip(row['evaluation_grid'],row['evaluation_commands']):
            args = shlex.split(command)
            if ev['kind']=='loss':
                assert '--generation-strategy' not in args
            else:
                assert args.count('--generation-strategy')==1
                assert args[args.index('--generation-strategy')+1]==ev.get('generation_strategy','full_prefix_recompute')


@pytest.mark.parametrize('strategy', ['cached', 'cached_fixed_slots', 'native', None])
def test_public_spec_rejects_unverified_strategy(spec, strategy):
    evaluations = spec['runs'][0]['evaluations']
    evaluations[0]['generation_strategy'] = strategy
    with pytest.raises(ValueError, match='strategy'):
        validate_evaluations(evaluations)


def test_loss_rejects_generation_strategy():
    with pytest.raises(ValueError, match='only to task'):
        validate_evaluations([dict(kind='loss', protocol={'split':'test'}, corpus='data',
            batch_rows=1, context=8, generation_strategy='auto')])


def test_legacy_manifest_verifies_without_rewriting(spec, tmp_path):
    build_posttraining(spec, tmp_path/'plan')
    path = tmp_path/'plan/manifest.json'
    manifest = json.loads(path.read_text())
    for row in manifest['runs'][0]['evaluations']:
        args = row['argv']; index = args.index('--generation-strategy')
        del args[index:index+2]
    path.write_text(json.dumps(manifest))
    before = path.read_bytes()
    assert verify_plan(path)==manifest
    assert path.read_bytes()==before


@pytest.mark.parametrize('policy,resolved', [('auto','cached_verified'),
    ('full_prefix_recompute','full_prefix_recompute'), ('cached_verified','cached_verified')])
def test_result_checks_generation_method(spec, policy, resolved):
    ev = dict(spec=spec['runs'][0]['evaluations'][0], identity='data')
    ev['spec']['generation_strategy'] = policy
    result = dict(checkpoint={'sha256':'checkpoint'}, data_identity='data',
        protocol=ev['spec'], metric=ev['spec']['metric'],
        generation_policy=policy, generation_strategy=resolved)
    validate_result(result, ev, 'checkpoint')
    result['generation_strategy'] = 'cached'
    with pytest.raises(ValueError, match='strategy'):
        validate_result(result, ev, 'checkpoint')
    del result['generation_policy']; del result['generation_strategy']
    with pytest.raises(ValueError, match='strategy'):
        validate_result(result, ev, 'checkpoint')
    del ev['spec']['generation_strategy']
    validate_result(result, ev, 'checkpoint')


@pytest.mark.parametrize('metric,native', [('mkvt_answer_exact','full_prefix_recompute'),
    ('mqar_query_accuracy','teacher_forced_next_token')])
def test_legacy_result_preserves_native_strategy(spec, metric, native):
    task = dict(spec['runs'][0]['evaluations'][0], metric=metric)
    ev = dict(spec=task, identity='data')
    result = dict(checkpoint={'sha256':'checkpoint'}, data_identity='data',
        protocol=task.copy(), metric=metric, generation_strategy=native)
    validate_result(result, ev, 'checkpoint')
    for strategy in ('cached', 'cached_verified'):
        result['generation_strategy'] = strategy
        with pytest.raises(ValueError, match='strategy'):
            validate_result(result, ev, 'checkpoint')
    result['generation_strategy'] = native
    task['generation_strategy'] = 'auto'
    with pytest.raises(ValueError, match='strategy'):
        validate_result(result, ev, 'checkpoint')
    del task['generation_strategy']
    result['checkpoint']['sha256'] = 'different'
    with pytest.raises(ValueError, match='checkpoint'):
        validate_result(result, ev, 'checkpoint')
