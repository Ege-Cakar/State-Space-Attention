"""Scorer retrofit onto a frozen Transformer: the converted reader is the Transformer when memory never fills, the
plan builds the SSA model from a Transformer parent, every update is hard, only the scorer moves, an interrupted run
resumes to the same weights, and the production config changes only what it declares."""
import copy
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments'))
import config_400m as C  # noqa: E402
from needle_task.slm import scorer_retrofit as sr
from needle_task.slm.data import file_hash, write_corpus
from needle_task.slm.models import LocalLM, make_model
from needle_task.slm.prepare import prepare_supervised_jsonl
from needle_task.slm.posttrain import build_posttraining
from needle_task.slm.train import train, validate_run
from test_slm_models import tiny
from test_slm_train import run_config, ssa_policy

SCORER = dict(dim=8, layers=1, age_gain=0., pos_feats=False)
LAYOUTS = [(2, 1), (1, 3)]                                   # (memory chunks, window chunks), chunk size 2


def corpus(path, split, tasks, start):
    """16-token rows (8 chunks), so every layout here must evict; only the last two tokens are supervised."""
    rows = [dict(task=task, input_ids=[(start + 5*i + 3*j) % 31 + 1 for j in range(16)], labels=[-100]*14 + [0, 0])
            for i, task in enumerate(tasks)]
    for row in rows: row['labels'][14:] = row['input_ids'][14:]
    path.with_suffix('.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    prepare_supervised_jsonl(path.with_suffix('.jsonl'), path, format='tokens', tokenizer_name='fixture',
                             tokenizer_revision='v1', split=split, vocab_size=32)
    return str(path)


def mark(M, w, reader_sha256='0'*64):
    return sr.marker(mem_chunks=M, window_chunks=w, chunk_size=2, scorer=SCORER, reader_sha256=reader_sha256)


@pytest.mark.parametrize('w', [1, 3])
def test_converted_reader_with_unfilled_memory_is_the_transformer(w):
    torch.manual_seed(3)
    cfg = tiny('transformer'); transformer = LocalLM(cfg).eval()
    ids = torch.randint(0, 32, (2, 24))                      # 12 chunks; memory of 12 never evicts
    model = make_model(sr.model_config(cfg, mark(12, w), 64)).eval()
    sr.load_reader(model, transformer.state_dict())
    assert not model.reader.cfg.seg_bias and not model.reader.seg.any()
    with torch.no_grad():
        assert torch.allclose(model(ids), transformer(ids), atol=1e-5)
        small = make_model(sr.model_config(cfg, mark(2, w), 64)).eval(); sr.load_reader(small, transformer.state_dict())
        assert (small(ids) - transformer(ids)).abs().max() > 1e-4      # eviction changes the read


def test_only_plain_full_attention_transformers_convert():
    cfg = tiny('transformer')
    for key, value in (('attention_window', 4), ('attention_multiplier', 2.), ('input_conv_width', 3)):
        bad = copy.deepcopy(cfg); bad['reader'][key] = value
        with pytest.raises(ValueError, match='plain full-attention'):
            sr.model_config(bad, mark(2, 1), 64)
    with pytest.raises(ValueError, match='plain full-attention'):
        sr.model_config(tiny('ssa'), mark(2, 1), 64)
    model = make_model(sr.model_config(cfg, mark(2, 1), 64))
    with pytest.raises(ValueError, match='one to one'):
        sr.load_reader(model, {k: v for k, v in LocalLM(cfg).state_dict().items() if 'blocks.1.ffn.w3' not in k})


@pytest.fixture(scope='module')
def parent(tmp_path_factory):
    """A completed task-trained Transformer: pretraining, then a multitask fine-tune."""
    root = tmp_path_factory.mktemp('parent')
    write_corpus(root/'data', [list(range(32))*16], vocab_size=32,
                 provenance={'tokenizer': dict(name='fixture', revision='v1', vocab_size=32)})
    cfg = run_config(root); cfg.update(context=16, total_tokens=250, global_batch_tokens=64)
    train(cfg, root/'pretrain', device='cpu')
    cfg.update(stage='finetune', family='multitask', total_tokens=None, max_steps=5,
               data=corpus(root/'mixed', 'train', ['mkvt', 'khop']*4, 4), protocol={'tasks': ['mkvt', 'khop']})
    checkpoint = train(cfg, root/'task', device='cpu', init_checkpoint=root/'pretrain/latest.pt')
    return root, cfg, checkpoint


def retrofit_spec(parent, root, M, w):
    from experiments.token_train import parse_args
    base, cfg, checkpoint = parent
    marker = mark(M, w); marker['reader_sha256'] = sr.reader_sha256(checkpoint, marker)
    run = copy.deepcopy(cfg); del run['model'], run['stage']
    args = vars(parse_args([]))
    args.update(recovery_defer=2, recovery_warmup=0, recovery_liveness_epochs=0, trigger_mode='rank', recovery_frac=1.,
                search_rows=2, recovery_weight=1., quest_shadow=True, quest_topk=1, mem_chunks=M, window_chunks=w, chunk_size=2)
    run.update(soft_fraction=0, max_steps=6, ssa_training=dict(ssa_policy(), recovery=args),
               protocol=dict(tasks=['mkvt', 'khop'], initialization=sr.INITIALIZATION,
                             optimizer_initialization='fresh_scorer_adamw', **{sr.KEY: marker}))
    evaluations = [dict(kind='task', protocol={'task': task, 'load': 'fixture'}, data=corpus(root/('eval-'+task), 'test', [task], start),
                        metric=metric, max_new_tokens=2, context_limit=16, skip_special_tokens=False, generation_length='reference_length')
                   for task, metric, start in [('mkvt', 'mkvt_answer_exact', 20), ('khop', 'khop_whole_sequence_exact', 21)]]
    path = base/'task/latest.pt'
    return dict(parents={'tx': dict(path=str(path), sha256=file_hash(path), stage='finetune')},
                runs=[dict(name='retrofit', parent='tx', config=run, evaluations=evaluations)],
                output_root=str(root/'outputs'), nproc_per_node=1, device='cpu')


@pytest.mark.parametrize('M,w', LAYOUTS)
def test_retrofit_trains_only_the_scorer_with_every_update_hard(parent, tmp_path, M, w):
    _, parent_cfg, checkpoint = parent
    entry = build_posttraining(retrofit_spec(parent, tmp_path, M, w), tmp_path/'plan')[0]
    cfg = json.loads(Path(entry['config']).read_text())
    reader = cfg['model']['reader']
    assert cfg['model']['architecture'] == 'ssa' and cfg['model']['scorer'] == SCORER and reader['seg_bias'] is False
    assert (reader['mem_chunks'], reader['window_chunks'], reader['chunk_size'], reader['max_seq_len']) == (M, w, 2, 16)
    assert all(reader[k] == parent_cfg['model']['reader'][k] for k in sr.SHARED)
    assert validate_run(cfg).soft_end == 0                                    # no soft update at any step
    out = train(cfg, entry['output'], device='cpu', init_checkpoint=entry['parent']['path'])
    assert out['step'] == out['hard_steps'] == 6 and [row['phase'] for row in out['history']] == ['hard']*6
    part = lambda state, owner: {k: v for k, v in state.items() if k.startswith(owner+'.')}
    converted = sr.convert_state(checkpoint['model'])
    assert set(part(out['model'], 'reader')) == set(converted) | set(sr.FRESH)
    assert all(torch.equal(out['model'][k], v) for k, v in converted.items()) and not out['model']['reader.seg'].any()
    torch.manual_seed(cfg['seed']); fresh = part(make_model(cfg['model']).state_dict(), 'scorer')
    assert any(not torch.equal(v, fresh[k]) for k, v in part(out['model'], 'scorer').items())
    assert any(row['grad_norm'] > 0 for row in out['history'])               # the scorer learned from the task loss, not only weight decay
    assert out['provenance']['parameter_count']['trainable'] == sum(v.numel() for v in fresh.values())
    assert out['provenance']['parent']['sha256'] == entry['parent']['sha256'] and out['provenance']['parent']['stage'] == 'finetune'
    train(cfg, tmp_path/'cut', device='cpu', init_checkpoint=entry['parent']['path'], stop_after=3)
    resumed = train(cfg, tmp_path/'cut', device='cpu', resume=True)
    assert all(torch.equal(v, out['model'][k]) for k, v in resumed['model'].items())


def test_retrofit_contract_rejects_soft_updates_a_changed_reader_and_a_wrong_parent(parent, tmp_path):
    base, _, checkpoint = parent
    entry = build_posttraining(retrofit_spec(parent, tmp_path, 2, 1), tmp_path/'plan')[0]
    cfg = json.loads(Path(entry['config']).read_text())
    for change in (dict(soft_fraction=.4), dict(stage='pretrain')):
        with pytest.raises(ValueError):
            validate_run(dict(cfg, **change))
    bad = copy.deepcopy(cfg); bad['model']['reader']['seg_bias'] = True
    with pytest.raises(ValueError, match='Scorer retrofit requires'):
        validate_run(bad)
    bad = copy.deepcopy(cfg); bad['ssa_training']['recovery']['window_chunks'] = 5
    with pytest.raises(ValueError, match='Scorer retrofit requires'):
        validate_run(bad)
    bad = copy.deepcopy(cfg); bad['protocol'][sr.KEY]['reader_sha256'] = '1'*64
    with pytest.raises(ValueError, match='Converted reader differs'):
        train(bad, tmp_path/'bad-hash', device='cpu', init_checkpoint=entry['parent']['path'])
    with pytest.raises(ValueError):                                           # an unfinished or pretraining parent
        train(cfg, tmp_path/'bad-parent', device='cpu', init_checkpoint=base/'pretrain/latest.pt')
    model = make_model(cfg['model']); sr.load_parent(model, checkpoint, cfg); sr.configure_trainable(model, cfg)
    sr.verify_frozen(model, cfg)
    with torch.no_grad(): next(model.reader.blocks.parameters()).add_(1e-3)
    with pytest.raises(ValueError, match='Frozen reader changed'):
        sr.verify_frozen(model, cfg)


@pytest.mark.parametrize('M,w', LAYOUTS)
def test_cached_decoding_matches_full_prefix_recomputation_without_segment_bias(M, w):
    from needle_task.slm.cached_decode import cached_greedy_generate
    from needle_task.slm.evaluate import greedy_generate
    torch.manual_seed(5)
    cfg = tiny('transformer'); model = make_model(sr.model_config(cfg, mark(M, w), 64)).eval()
    sr.load_reader(model, LocalLM(cfg).state_dict())
    prompt = torch.randint(1, 32, (1, 21))
    kw = dict(max_new_tokens=12, context_limit=64, device='cpu')
    assert torch.equal(cached_greedy_generate(model, prompt, **kw)['sequences'], greedy_generate(model, prompt, **kw)['sequences'])


DATA = '/DATA'   # derivation only builds paths
PILOT = 'posttrain/scorer-retrofit/transformer-2k/m34-w1/pilot'


def changed(a, b, path=''):
    out = set()
    for key in {*a, *b}:
        x, y = a.get(key), b.get(key)
        out |= changed(x, y, path + key + '.') if isinstance(x, dict) and isinstance(y, dict) else ({path + key} if x != y else set())
    return out


def test_production_retrofit_config_is_hard_at_both_ends_and_changes_only_what_it_declares():
    """The exact production config (derived from the stored configs, with a placeholder reader hash) against the
    recipe of the equal-family pilot it starts from."""
    from needle_task.slm.train import phase_options
    cfg = C.chain(PILOT, DATA); schedule = validate_run(cfg)
    assert (schedule.soft_end, schedule.steps, cfg['soft_fraction']) == (0, 1560, 0)
    assert all(phase_options(cfg, schedule, step, step + 1, step)['anneal'] is None for step in (0, 1, 779, 1559))
    reader = cfg['model']['reader']
    assert (reader['mem_chunks'], reader['window_chunks'], reader['chunk_size']) == (34, 1, 16) == tuple(C.load(PILOT)['args']['layout']) + (16,)
    assert (reader['mem_chunks'] + reader['window_chunks'] + 1) * 16 == 576 and reader['seg_bias'] is False
    assert cfg['model']['scorer'] == dict(age_gain=0., dim=640, layers=2, pos_feats=False)
    assert all(reader[k] == C.chain(C.load(PILOT)['parent'], DATA)['model']['reader'][k] for k in sr.SHARED)
    short = copy.deepcopy(cfg); short.update(max_steps=20, checkpoint_every=1, retain_checkpoints=False, wandb=None)
    short['optimizer']['warmup_steps'] = 2
    assert validate_run(short).soft_end == 0                                 # a shortened config of the same recipe
    assert changed(C.chain(C.load(PILOT)['args']['recipe'], DATA), cfg) == {'soft_fraction', 'wandb.name',
        'model.reader.d_ff', 'model.reader.kv_dtype', 'model.reader.seg_bias', 'protocol.initialization',
        'protocol.optimizer_initialization', 'protocol.scorer_retrofit'}
