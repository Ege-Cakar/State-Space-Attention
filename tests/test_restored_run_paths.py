"""Run-specific paths must accept their recorded runs."""
import copy
import json
import sys

import pytest
import torch

from needle_task.slm import posttrain, scorer_refinement
from needle_task.slm.data import write_corpus
from needle_task.slm.train import train
from test_slm_posttrain import corpus, spec
from test_slm_train import run_config, ssa_policy


def test_frozen_reader_refinement_trains_only_the_scorer(tmp_path):
    from experiments.token_train import parse_args
    write_corpus(tmp_path/'data', [list(range(32))*16], vocab_size=32,
                 provenance={'tokenizer': dict(name='fixture', revision='v1', vocab_size=32)})
    cfg = run_config(tmp_path, 'ssa')
    cfg.update(context=16, total_tokens=250, global_batch_tokens=64)
    cfg['ssa_training'] = ssa_policy()
    args = vars(parse_args([]))
    args.update(recovery_defer=2, recovery_warmup=0, recovery_liveness_epochs=0, trigger_mode='rank',
                recovery_frac=1., search_rows=2, recovery_weight=1., quest_shadow=True, quest_topk=1)
    cfg['ssa_training']['recovery'] = args
    train(cfg, tmp_path/'pretrain', device='cpu')
    cfg.update(stage='finetune', family='multitask', total_tokens=None, max_steps=5,
               data=corpus(tmp_path/'mixed', 'train', ['mkvt', 'khop']*4, 4), protocol={'tasks': ['mkvt', 'khop']})
    pilot = train(cfg, tmp_path/'pilot', device='cpu', init_checkpoint=tmp_path/'pretrain/latest.pt')
    frozen = copy.deepcopy(cfg)
    frozen['ssa_training']['distill_weight'] = 0.
    frozen.update(family='mkvt', soft_fraction=.1, max_steps=10,
                  data=corpus(tmp_path/'mkvt', 'train', ['mkvt']*8, 4),
                  protocol=dict(recipe=scorer_refinement.RECIPE, initialization=scorer_refinement.INITIALIZATION,
                                optimizer_initialization='fresh_scorer_adamw',
                                reader_sha256=scorer_refinement.reader_hash_from_checkpoint(pilot)))
    out = train(frozen, tmp_path/'frozen', device='cpu', init_checkpoint=tmp_path/'pilot/latest.pt')
    part = lambda ck, owner: {k: v for k, v in ck['model'].items() if k.startswith(owner+'.')}
    assert all(torch.equal(v, pilot['model'][k]) for k, v in part(out, 'reader').items())
    assert any(not torch.equal(v, pilot['model'][k]) for k, v in part(out, 'scorer').items())
    assert out['provenance']['parameter_count']['trainable'] == sum(v.numel() for v in part(out, 'scorer').values())


def test_legacy_evaluation_reproduces_full_prefix_recompute(spec, tmp_path, monkeypatch):
    row = posttrain.build_posttraining(spec, tmp_path/'plan')[0]
    path = tmp_path/'plan/manifest.json'
    manifest = json.loads(path.read_text())
    ev = manifest['runs'][0]['evaluations'][0]
    assert ev['argv'][ev['argv'].index('--generation-strategy')+1] == 'full_prefix_recompute'
    del ev['argv'][ev['argv'].index('--generation-strategy'):][:2]  # recorded plans carry no strategy
    path.write_text(json.dumps(manifest))
    seen = []
    monkeypatch.setattr('needle_task.slm.evaluate.main', seen.append)
    monkeypatch.setattr(sys, 'argv', ['posttrain', 'evaluate', '--manifest', str(path), '--name', row['name'],
                                      '--index', '0', '--output', ev['output']])
    posttrain.main()
    assert seen[0][seen[0].index('--generation-strategy')+1] == 'full_prefix_recompute'


def test_parity_probes_can_still_request_unverified_cached_decoding(tmp_path):
    from needle_task.slm import evaluate
    from test_slm_cached_decode import model
    from test_slm_cached_resume import _write_supervised
    m = model()
    rows = [dict(task='khop', input_ids=list(range(1, n+1))+[0]*5, labels=[-100]*n+[0]*5, prompt_length=n) for n in (7, 8)]
    _write_supervised(tmp_path/'data', rows, vocab_size=31, provenance={})
    args = dict(metric='khop_whole_sequence_exact', max_new_tokens=5, context_limit=16, device='cpu',
                generation_length='reference_length', include_predictions=True)
    full = evaluate.evaluate_prepared(m, tmp_path/'data', **args, generation_strategy='full_prefix_recompute')
    cached = evaluate.evaluate_prepared(m, tmp_path/'data', **args, generation_strategy='cached')
    assert cached['generation_strategy'] == 'cached' and cached['predictions'] == full['predictions']
    assert evaluate.resolve_generation_strategy(m, 'mqar_query_accuracy', 'cached') == 'teacher_forced_next_token'
    with pytest.raises(SystemExit):  # programmatic only: the CLI and plan specs still refuse it
        evaluate.main(['task', '--checkpoint', 'x', '--data', 'x', '--metric', 'mkvt_answer_exact', '--context-limit', '8',
                       '--generation-length', 'reference_length', '--device', 'cpu', '--generation-strategy', 'cached'])
