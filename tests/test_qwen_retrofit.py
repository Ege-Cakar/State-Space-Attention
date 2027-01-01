"""Scorer retrofit onto frozen Qwen3, on the tiny random Qwen3 of test_qwen_ssa.py: the ordinary trainer runs hard
updates that move only the scorer, checkpoints hold the scorer and resume exactly, supervised-only logits give the loss
and scorer gradient of full logits, and the production configs differ from the pilot recipe only as declared."""
import copy
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('transformers')
from needle_task.slm import qwen_retrofit as qr
from needle_task.slm.data import ExampleCorpus, write_examples
from needle_task.slm.prepare import prepare_supervised_jsonl
from needle_task.slm.scorer_refinement import state_hash
from needle_task.slm.train import train, validate_run
from test_qwen_ssa import V, tiny_qwen
from test_slm_train import ssa_policy

C, LENGTH = 4, 36                                            # 9 chunks per row: every layout below must evict
SCORER = dict(dim=8, layers=1, age_gain=0., pos_feats=False)
LAYOUTS = [(2, 1), (1, 3)]                                   # (memory chunks, window chunks)
PHASE = dict(anneal=None, read_ste=True, ste_centered=True, detach_scorer_emb=False, sample_temp=0.)


@pytest.fixture(scope='module')
def weights(tmp_path_factory):
    path = tmp_path_factory.mktemp('qwen'); tiny_qwen(4).save_pretrained(path)
    return str(path)


def mark(weights, M, w, supervised=False):
    return qr.marker(model=weights, revision='fixture', mem_chunks=M, window_chunks=w, chunk_size=C, scorer=SCORER, supervised_logits=supervised)


def built(weights, M, w, seed=7):
    from transformers import AutoModelForCausalLM
    return qr.build(AutoModelForCausalLM.from_pretrained(weights, torch_dtype=torch.float32), mark(weights, M, w), seed)


def run_config(root, weights, M, w, supervised=False):
    from experiments.token_train import parse_args
    tasks = ['vt', 'cwe']
    rows = [dict(task=tasks[i % 2], input_ids=[(7*i + 3*j) % (V - 1) + 1 for j in range(LENGTH)]) for i in range(8)]
    for row in rows: row['labels'] = [-100]*(LENGTH - 3) + row['input_ids'][-3:]
    data = root/'data'
    if not data.exists():
        (root/'rows.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        prepare_supervised_jsonl(root/'rows.jsonl', data, format='tokens', tokenizer_name='fixture', tokenizer_revision='v1',
                                 split='train', vocab_size=V)
    args = vars(parse_args([]))
    args.update(recovery_defer=2, recovery_warmup=0, recovery_liveness_epochs=0, trigger_mode='rank', recovery_frac=1.,
                search_rows=2, recovery_weight=1., quest_shadow=True, quest_topk=1, mem_chunks=M, window_chunks=w, chunk_size=C)
    protocol = dict(tasks=tasks, initialization=qr.INITIALIZATION, optimizer_initialization='fresh_scorer_adamw',
                    loss_reduction='global_example_mean', **{qr.KEY: mark(weights, M, w, supervised)})
    if not supervised:
        protocol['context_language_loss'] = dict(weight=1., tasks=sorted(tasks), reduction='global_example_mean')
    return dict(model=qr.model_config(built(weights, M, w)), stage='finetune', family='ruler', seed=7, data=str(data),
        context=LENGTH, total_tokens=None, max_steps=6, global_batch_tokens=2*LENGTH, soft_fraction=0,
        optimizer=dict(lr=.01, betas=[.9, .95], weight_decay=0., eps=1e-8, warmup_steps=1, min_lr_ratio=0., clip_norm=1., decay='matrix'),
        precision='float32', micro_batch_size=1, grad_checkpoint=False, checkpoint_every=1, retain_checkpoints=False,
        ssa_training=dict(ssa_policy(), recovery=args), data_order='stored', wandb=None, protocol=protocol)


@pytest.mark.parametrize('supervised', [False, True])
@pytest.mark.parametrize('M,w', LAYOUTS)
def test_trainer_moves_only_the_scorer_with_every_update_hard_and_resumes(weights, tmp_path, M, w, supervised):
    cfg = run_config(tmp_path, weights, M, w, supervised)
    assert validate_run(cfg).soft_end == 0                                    # no soft update at any step
    out = train(cfg, tmp_path/'full', device='cpu')
    assert out['step'] == out['hard_steps'] == 6 and [row['phase'] for row in out['history']] == ['hard']*6
    assert out['model'] and all(name.startswith('scorer.') for name in out['model'])          # scorer-only checkpoint
    fresh = built(weights, M, w)
    assert out[qr.KEY] == dict(model=weights, revision='fixture', reader_sha256=state_hash(fresh.reader.state_dict()))
    assert set(out['model']) == set(qr.scorer_state(fresh))
    # No weight decay here, so any change in the scorer comes from a gradient through an eviction decision.
    assert any(not torch.equal(v, qr.scorer_state(fresh)[k]) for k, v in out['model'].items())
    assert all(row['grad_norm'] > 0 for row in out['history'])
    assert out['provenance']['parameter_count']['trainable'] == sum(v.numel() for v in out['model'].values())
    assert out['provenance']['parent'] is None
    train(cfg, tmp_path/'cut', device='cpu', stop_after=3)
    saved = torch.load(tmp_path/'cut/latest.pt', weights_only=False)
    assert saved['step'] == 3 and all(name.startswith('scorer.') for name in saved['model'])
    resumed = train(cfg, tmp_path/'cut', device='cpu', resume=True)
    assert resumed['history'] == out['history'] and all(torch.equal(v, out['model'][k]) for k, v in resumed['model'].items())


def test_resume_refuses_another_reader_and_another_config(weights, tmp_path):
    cfg = run_config(tmp_path, weights, 2, 1)
    train(cfg, tmp_path/'run', device='cpu', stop_after=2)
    changed = copy.deepcopy(cfg); changed['seed'] = 8
    with pytest.raises(ValueError, match='identity'):
        train(changed, tmp_path/'run', device='cpu', resume=True)
    checkpoint = torch.load(tmp_path/'run/latest.pt', weights_only=False)
    other = built(weights, 2, 1)
    with torch.no_grad(): other.reader.blocks[0].ffn.up_proj.weight.add_(1e-3)
    with pytest.raises(ValueError, match='different Qwen reader'):
        qr.load_checkpoint(other, checkpoint)
    same = built(weights, 2, 1, seed=99); qr.load_checkpoint(same, checkpoint)
    assert all(torch.equal(v, checkpoint['model'][k]) for k, v in qr.scorer_state(same).items())


def test_frozen_check_catches_a_trainable_or_changed_reader(weights):
    model = built(weights, 2, 1); cfg = dict(protocol={qr.KEY: mark(weights, 2, 1)})
    assert qr.verify_frozen(model, cfg, rehash=True)['reader_sha256'] == state_hash(model.reader.state_dict())
    with torch.no_grad(): model.reader.tok.weight.add_(1e-3)
    with pytest.raises(ValueError, match='changed during training'):
        qr.verify_frozen(model, cfg, rehash=True)
    model.reader.tok.weight.requires_grad_(True)
    with pytest.raises(ValueError, match='gradient contract'):
        qr.verify_frozen(model, cfg)


@pytest.mark.parametrize('M,w', LAYOUTS)
def test_supervised_only_logits_give_the_same_loss_and_scorer_gradient(weights, M, w):
    model = built(weights, M, w); torch.manual_seed(1)
    ids = torch.randint(1, V, (3, LENGTH)); labels = torch.full_like(ids, -100)
    for row, count in enumerate((1, 4, 2)): labels[row, -count:] = ids[row, -count:]       # ragged answer lengths
    labels[2, 10] = ids[2, 10]                                                             # and a supervised token mid-row
    mask = torch.ones_like(ids, dtype=torch.bool)
    on = dict(protocol={'initialization': qr.INITIALIZATION, qr.KEY: mark(weights, M, w, True)})
    off = dict(protocol={'initialization': qr.INITIALIZATION, qr.KEY: mark(weights, M, w, False)})

    def run(cfg):
        model.zero_grad()
        with qr.supervised_positions(model, labels, cfg) as picked:
            logits = model(ids, attention_mask=mask, phase=PHASE)
        if picked is None:
            losses = F.cross_entropy(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), reduction='none', ignore_index=-100).view(3, -1)
        else:
            assert logits.shape == (3, 4, V) and model.reader.norm.positions is None
            losses = qr.supervised_cross_entropy(logits, labels, *picked)
        losses.sum().backward()
        return losses.detach(), [p.grad.clone() for p in model.scorer.parameters()]
    (full, full_grad), (few, few_grad) = run(off), run(on)
    assert full.shape == few.shape and torch.allclose(full, few, atol=1e-5) and int((few != 0).sum()) == 8
    assert any(g.abs().max() > 0 for g in full_grad)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(full_grad, few_grad))


def test_contract_rejects_soft_updates_no_ste_and_context_loss_with_supervised_logits(weights, tmp_path):
    cfg = run_config(tmp_path, weights, 2, 1); validate_run(cfg)
    for edit in (lambda c: c.update(soft_fraction=.4), lambda c: c['ssa_training'].update(read_ste=False),
                 lambda c: c['ssa_training'].update(recovery=None), lambda c: c['protocol'][qr.KEY].update(supervised_logits=True),
                 lambda c: c['model']['reader'].update(seg_bias=True), lambda c: c['protocol'][qr.KEY].update(mem_chunks=3)):
        bad = copy.deepcopy(cfg); edit(bad)
        with pytest.raises(ValueError):
            validate_run(bad)
    wrong = copy.deepcopy(cfg); wrong['model']['reader']['d_ff'] += 1
    with pytest.raises(ValueError, match='differ from the loaded Qwen3'):
        qr.make_model(wrong)


def test_scorer_sizes_at_qwen3_1p7b():
    from needle_task.ssa import SSAConfig
    from needle_task.ssa_parallel import TokenScorer
    cfg = SSAConfig(vocab_size=151936, d_model=2048, n_layers=28, n_heads=16, d_ff=6144, chunk_size=16, mem_chunks=34,
                    window_chunks=1, dropout=0., max_seq_len=32768)
    with torch.device('meta'):
        count = {name: sum(p.numel() for p in TokenScorer(cfg, **scorer).parameters()) for name, scorer in qr.SCORERS.items()}
    assert count == dict(standard=14455040, large=209302016)
    assert .10 <= count['large']/qr.QWEN3_1P7B['parameters'] <= .13


def test_wide_vocabulary_corpus_round_trips_and_narrow_corpora_are_unchanged(tmp_path):
    rows = [dict(input_ids=[151935, 70000, 5, 65536], labels=[-100, -100, 5, 65536]), dict(input_ids=[1, 2], labels=[-100, 2])]
    manifest = write_examples(tmp_path/'wide', rows, vocab_size=151936, provenance={})
    corpus = ExampleCorpus(tmp_path/'wide', verify=True)
    assert manifest['token_dtype'] == '<u4' and corpus.tokens.tolist() == [151935, 70000, 5, 65536, 1, 2]
    ids, labels, mask = corpus.batch(0, 2, 5)
    assert ids[0].tolist() == [151935, 70000, 5, 65536, 0] and labels[0].tolist() == [-100, -100, 5, 65536, -100] and mask[1].sum() == 2
    narrow = write_examples(tmp_path/'narrow', [dict(input_ids=[1, 2], labels=[-100, 2])], vocab_size=65536, provenance={})
    assert 'token_dtype' not in narrow and ExampleCorpus(tmp_path/'narrow').tokens.dtype == '<u2'


def test_reader_settings_from_the_config_alone_match_the_built_model(weights):
    from transformers import AutoConfig
    for M, w in LAYOUTS:
        assert qr.reader_settings(AutoConfig.from_pretrained(weights), mark(weights, M, w)) == qr.model_config(built(weights, M, w))['reader']


class Characters:
    """One token per character: the source tokenizer."""
    def decode(self, ids): return ''.join(chr(i) for i in ids)


class Pairs:
    """One token per two characters, with ids past uint16: the target tokenizer."""
    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return [70000 + (ord(text[i]) * 131 + (ord(text[i + 1]) if i + 1 < len(text) else 0)) % 80000 for i in range(0, len(text), 2)]


def test_retokenization_keeps_order_tasks_and_answer_labels(tmp_path):
    from needle_task.slm.qwen_retrofit_data import retokenize
    texts = [('vt', 'find the value', ' 12345'), ('mkvt', 'skip me', ' 9'), ('cwe', 'count words now', ' a, b'), ('vt', 'second', ' xyz')]
    rows = [dict(task=task, input_ids=[ord(c) for c in prompt + answer], labels=[-100]*len(prompt) + [ord(c) for c in answer],
                 prompt_length=len(prompt), outputs=[answer.strip()]) for task, prompt, answer in texts]
    (tmp_path/'rows.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    prepare_supervised_jsonl(tmp_path/'rows.jsonl', tmp_path/'source', format='tokens', tokenizer_name='characters',
                             tokenizer_revision='v1', split='train', vocab_size=256)
    identity = dict(name='pairs', revision='v1', vocab_size=151936)
    out = retokenize(tmp_path/'source', tmp_path/'target', source_tokenizer=Characters(), target_tokenizer=Pairs(),
                     target_identity=identity, vocab_size=151936, tasks=['vt', 'cwe'], split='train')
    corpus = ExampleCorpus(tmp_path/'target', verify=True); target = Pairs()
    records = [json.loads(line) for line in (tmp_path/'target/records.jsonl').read_text().splitlines()]
    kept = [t for t in texts if t[0] != 'mkvt']
    assert out['examples'] == 3 and out['task_examples'] == dict(vt=2, cwe=1) and out['token_dtype'] == '<u4'
    assert [r['task'] for r in records] == [t[0] for t in kept] and [r['source_row'] for r in records] == [0, 2, 3]
    for i, (task, prompt, answer) in enumerate(kept):
        a, b = int(corpus.offsets[i]), int(corpus.offsets[i + 1]); head, tail = target.encode(prompt, False), target.encode(answer, False)
        assert corpus.tokens[a:b].tolist() == head + tail and corpus.labels[a:b].tolist() == [-100]*len(head) + tail
        assert records[i]['prompt_length'] == len(head) and records[i]['outputs'] == [answer.strip()]
    assert out['max_tokens'] == max(len(target.encode(p, False)) + len(target.encode(a, False)) for _, p, a in kept)
    assert corpus.manifest['provenance']['tokenizer'] == identity
    with pytest.raises(ValueError, match='requested tasks'):
        retokenize(tmp_path/'source', tmp_path/'missing', source_tokenizer=Characters(), target_tokenizer=Pairs(),
                   target_identity=identity, vocab_size=151936, tasks=['vt', 'fwe'], split='train')


sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments'))
import config_400m  # noqa: E402

DATA = '/DATA'                                              # derivation only builds paths
RECIPE = 'posttrain/pilot/ssa-equal-recovery'
STAGE1 = {layout: f'hf/train/qwen3-1.7b-base/{layout}/stage1' for layout in ('m34-w1', 'm22-w13')}


def qwen3_1p7b_config():
    from transformers import Qwen3Config
    return Qwen3Config(vocab_size=151936, hidden_size=2048, intermediate_size=6144, num_hidden_layers=28, num_attention_heads=16,
                       num_key_value_heads=8, head_dim=128, max_position_embeddings=32768, rope_theta=1000000, bos_token_id=151643,
                       eos_token_id=151643)


@pytest.mark.parametrize('layout', STAGE1)
def test_production_configs_validate_are_hard_and_differ_from_the_pilot_only_as_declared(layout):
    from needle_task.slm.prepare import RULER_TASKS
    from needle_task.slm.train import phase_options
    pilot, cfg = config_400m.chain(RECIPE, DATA), config_400m.chain(STAGE1[layout], DATA)
    M, w = config_400m.load(STAGE1[layout])['args']['layout']
    assert cfg['model']['reader'] == qr.reader_settings(qwen3_1p7b_config(), cfg['protocol'][qr.KEY])   # the recorded reader settings
    schedule = validate_run(cfg)
    assert schedule.soft_end == 0 and schedule.steps == 1560 and cfg['global_batch_tokens'] == 64*8192
    for step in (0, 1, 779, 1559):                                    # every update is hard, with the read STE
        phase = phase_options(cfg, schedule, step, step + 1, step)
        assert phase['anneal'] is None and phase['read_ste'] and step >= schedule.soft_end
    reader = cfg['model']['reader']
    assert (reader['mem_chunks'], reader['window_chunks'], reader['chunk_size'], reader['seg_bias'], reader['dropout']) == (M, w, 16, False, 0.)
    assert (reader['d_model'], reader['n_layers'], reader['n_heads'], reader['d_ff'], reader['vocab_size'], reader['max_seq_len']) == (2048, 28, 16, 6144, 151936, 32768)
    assert cfg['model']['scorer'] == qr.SCORERS['standard'] and cfg['protocol'][qr.KEY]['revision'] == 'ea980cb0a6c2ae4b936e82123acc929f1cec04c1'
    assert 'context_language_loss' in cfg['protocol'] and cfg['protocol']['tasks'] == list(RULER_TASKS)
    recovery, old = cfg['ssa_training']['recovery'], pilot['ssa_training']['recovery']
    changed = {k for k in old if recovery[k] != old[k]}
    assert set(recovery) == set(old) and changed <= {'mem_chunks', 'window_chunks', 'seg_bias', 'dropout', 'scorer_dim', 'scorer_layers',
                                                     'd_model', 'd_ff', 'n_layers', 'n_heads', 'rope_theta', 'max_seq_len'}
    assert {k: v for k, v in cfg['ssa_training'].items() if k != 'recovery'} == {k: v for k, v in pilot['ssa_training'].items() if k != 'recovery'}
    same = ('stage', 'seed', 'max_steps', 'total_tokens', 'optimizer', 'precision', 'grad_checkpoint', 'retain_checkpoints', 'data_order')
    assert all(cfg[k] == pilot[k] for k in same) and cfg['micro_batch_size'] == 1 and cfg['family'] == 'ruler'


def test_pilot_recipe_runs_on_the_adapter_through_a_recovery_flush(weights, tmp_path):
    """The production optimizer, eviction sampling and recovery settings (gradient checkpointing on), on the tiny
    Qwen3: eight hard updates so the deferred recovery flush runs at the eighth, with only the scorer in the checkpoint."""
    small = run_config(tmp_path, weights, 2, 1)
    cfg = qr.pilot_config(config_400m.chain(RECIPE, DATA), small['model']['reader'], 'standard', small['data'], LENGTH)
    cfg['model']['scorer'] = SCORER
    cfg['protocol'].update(tasks=['vt', 'cwe'], context_language_loss=dict(weight=1., tasks=['cwe', 'vt'], reduction='global_example_mean'),
                           **{qr.KEY: mark(weights, 2, 1)})
    cfg['ssa_training']['recovery'].update(mem_chunks=2, window_chunks=1, chunk_size=C, cuda_graphs=False, device='cpu')
    cfg.update(precision='float32', wandb=None, max_steps=8, global_batch_tokens=8*LENGTH, retain_checkpoints=False)
    cfg['optimizer']['warmup_steps'] = 1
    out = train(cfg, tmp_path/'run', device='cpu')
    assert out['step'] == 8 and [r['phase'] for r in out['history']] == ['hard']*8
    assert out['history'][-1]['buffered_rows'] == 8 and all(r['buffered_rows'] == 0 for r in out['history'][:-1])
    assert all(name.startswith('scorer.') for name in out['model']) and all(r['grad_norm'] > 0 for r in out['history'])
    assert all(r['context_language_targets'] > 0 for r in out['history'])
