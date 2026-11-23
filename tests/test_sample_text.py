"""The text-sampling diagnostic: document choice, nucleus sampling, checkpoint pairs and resumable output."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.diagnostics import sample_text  # noqa: E402
from needle_task.slm.data import TokenCorpus, write_corpus  # noqa: E402
from needle_task.slm.evaluate import greedy_generate, load_checkpoint_model  # noqa: E402
from needle_task.slm.train import train  # noqa: E402
from test_slm_train import run_config, ssa_policy  # noqa: E402


@pytest.fixture(scope='module')
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp('sample')
    write_corpus(root/'data', [list(range(32))*16], vocab_size=32, provenance={})
    write_corpus(root/'test', [list(range(1, 6)), list(range(2, 14)), list(range(3, 9)), list(range(4, 16))],
                 vocab_size=32, provenance={'tokenizer': dict(name='fixture', revision='v1', vocab_size=32)})
    cfg = run_config(root, 'ssa')
    cfg.update(context=16, total_tokens=250, global_batch_tokens=64, ssa_training=ssa_policy())
    return root, train(cfg, root/'run', device='cpu')


def test_documents_takes_the_first_long_enough_in_order(run):
    corpus = TokenCorpus(run[0]/'test')
    assert sample_text.documents(corpus, 2, 6).tolist() == [list(range(2, 8)), list(range(3, 9))]
    with pytest.raises(ValueError, match='Only 2 documents'):
        sample_text.documents(corpus, 3, 7)


def test_nucleus_is_seeded_and_tends_to_greedy(run):
    model, _ = load_checkpoint_model(run[0]/'run/latest.pt')
    prompts = sample_text.documents(TokenCorpus(run[0]/'test'), 2, 4)
    sample = lambda top_p, seed: sample_text.nucleus_generate(model, prompts, max_new_tokens=6, top_p=top_p,
                                                              temperature=1., seed=seed)
    greedy = greedy_generate(model, prompts, max_new_tokens=6, context_limit=10, device='cpu')['sequences']
    assert torch.equal(sample(1e-9, 0), greedy)
    assert torch.equal(sample(.9, 3), sample(.9, 3))


def test_checkpoints_come_as_label_path_pairs():
    assert sample_text.checkpoints(['--a', 'x', '--b-c', 'y']) == [('a', 'x'), ('b-c', 'y')]
    for bad in ([], ['--a'], ['a', 'x'], ['--a', 'x', 'y']):
        with pytest.raises(SystemExit):
            sample_text.checkpoints(bad)


def test_main_writes_every_model_and_skips_finished_ones(run, tmp_path, monkeypatch):
    class Tokenizer:
        decode = staticmethod(lambda ids: ' '.join(map(str, ids)))
    monkeypatch.setattr(sample_text, '_load_tokenizer', lambda manifest: Tokenizer())
    root, _ = run
    args = ['--first', str(root/'run/latest.pt'), '--corpus', str(root/'test'), '--second', str(root/'run/latest.pt'),
            '--output', str(tmp_path/'out'), '--device', 'cpu', '--documents', '2', '--prompt-tokens', '4',
            '--new-tokens', '6', '--top-p', '.9', '--temperature', '1', '--seed', '0']
    sample_text.main(args)
    result = json.loads((tmp_path/'out/first.json').read_text())
    assert [s['prompt'] for s in result['samples']] == ['2 3 4 5', '4 5 6 7']
    assert result['samples'][0]['reference'] == '6 7 8 9 10 11'
    assert all(len(s[k].split()) == 6 for s in result['samples'] for k in ('greedy', 'nucleus'))
    assert result['protocol'] == dict(corpus_identity=TokenCorpus(root/'test').identity, documents=2, prompt_tokens=4,
                                      new_tokens=6, top_p=.9, temperature=1., seed=0)
    assert json.loads((tmp_path/'out/second.json').read_text())['samples'] == result['samples']  # same weights
    md = (tmp_path/'out/samples.md').read_text()
    assert md.index('### first') < md.index('### second')
    monkeypatch.setattr(sample_text, 'load_checkpoint_model', None)  # a finished checkpoint is not reloaded
    sample_text.main(args)
