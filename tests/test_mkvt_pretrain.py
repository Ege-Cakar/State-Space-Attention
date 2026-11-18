"""Name randomization and LR hold (exact production args at toy scale)."""
import json
import random
import subprocess
import sys
from argparse import Namespace
from dataclasses import replace

import pytest
import torch
from needle_task import train
from needle_task.config import DataConfig
from needle_task.data import NeedleDataset, Tokenizer, generate_example, randomize_names
from needle_task.train import lr_factor, schedule_factor, validate_lr_schedule
from test_training_compatibility import ROOT, exact

sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


STORY = ('Once upon a time there was a girl named Lily. Lily had a dog named Max. "Come here, Max," said Lily. '
         'The dog ran to Lily and Max was happy. The end.')


def test_randomize_names_replaces_repeated_mid_sentence_names_consistently():
    out = randomize_names(STORY, random.Random(3))
    assert out != STORY and 'Lily' not in out and 'Max' not in out
    assert out.count('The ') == STORY.count('The ') and 'Once' in out   # sentence openers are kept
    new_lily = out.split('named ')[1].split('.')[0]
    assert out.count(new_lily) == STORY.count('Lily') and new_lily[0].isupper() and 3 <= len(new_lily) <= 7
    assert randomize_names(STORY, random.Random(3)) == out             # deterministic in the rng
    assert randomize_names('The cat sat. The cat ran.', random.Random(0)) == 'The cat sat. The cat ran.'


@pytest.fixture
def cfg(tmp_path):
    corpus = tmp_path / 'stories.txt'
    corpus.write_text('<|endoftext|>'.join((STORY + ' ') * 30 + str(i) for i in range(30)))
    return DataConfig(task='lm_text', context_length=256, lm_split_docs=True, train_examples=32, val_examples=4,
                      text_path=str(corpus), lm_min_doc_chars=1024)


def test_language_examples_change_only_when_enabled_and_task_stages_never(cfg):
    for i in range(8):
        plain, on = generate_example(cfg, random.Random(i)), generate_example(replace(cfg, lm_name_randomize=1.), random.Random(i))
        assert generate_example(replace(cfg, lm_name_randomize=0.), random.Random(i)) == plain
        assert len(on.sequence) == len(plain.sequence) or 'Lily' in plain.sequence
        assert on.sequence != plain.sequence and 'Lily' not in on.sequence
    task = replace(cfg, task='lm_vt', context_length=1024, num_pairs=2, num_triggered=2, key_length=3, value_length=2,
                   chain_length=1, alias_query='name')
    for i in range(4):
        assert generate_example(replace(task, lm_name_randomize=1.), random.Random(i)) == generate_example(task, random.Random(i))
    half = sum(generate_example(replace(cfg, lm_name_randomize=.5), random.Random(i)).sequence != generate_example(cfg, random.Random(i)).sequence for i in range(40))
    assert 5 < half < 35


def test_schedule_factor_holds_then_matches_the_short_cosine():
    short = Namespace(lr=3e-4, lr_decay='cosine', lr_min_frac=.1, epochs=150, lr_hold_epochs=0)
    long = Namespace(lr=3e-4, lr_decay='cosine', lr_min_frac=.1, epochs=339, lr_hold_epochs=189)
    assert all(schedule_factor(long, e) == 1. for e in range(1, 190))
    for e in range(1, 151):
        assert schedule_factor(long, e + 189) == schedule_factor(short, e) == lr_factor(e, 150, 'cosine', .1)
    validate_lr_schedule(long)
    for bad in (-1, 339):
        with pytest.raises(ValueError): validate_lr_schedule(Namespace(lr=3e-4, lr_decay='cosine', lr_min_frac=.1, epochs=339, lr_hold_epochs=bad))
    with pytest.raises(ValueError):
        validate_lr_schedule(long, {'args': {**vars(long), 'lr_hold_epochs': 0}})


def test_tiny_production_path_with_hold_and_randomized_names(cfg, tmp_path):
    save = tmp_path / 'ckpt'
    argv = ['--model-factory', 'needle_task.model:build_model', '--n-layers', '2', '--d-model', '32', '--d-ff', '64', '--n-heads', '2',
            '--task', 'lm_vt', '--text-path', cfg.text_path, '--context-length', '1024', '--lm-split-docs', '--lm-min-doc-chars', '1024',
            '--num-pairs', '8', '--num-triggered', '8', '--key-length', '3', '--value-length', '2', '--chain-length', '1',
            '--alias-query', 'name', '--query-predictability', '1', '--train-examples', '16', '--val-examples', '4', '--vt-lm-loss', '1.0',
            '--curriculum', '--stage-gate', '0.9', '--stage-max-epochs', '5', '--haystack', 'filler', '--max-seq-len', '2048',
            '--device', 'cpu', '--dropout', '0.1', '--batch-size', '8', '--grad-clip', '1', '--fresh-data', '--noise-every', '0',
            '--epochs', '153', '--lr', '3e-4', '--seed', '0', '--generation-examples', '2', '--language-stage-epochs', '2',
            '--lr-decay', 'cosine', '--lr-min-frac', '0.1', '--lr-hold-epochs', '3', '--lm-name-randomize', '1', '--eval-final-task',
            '--mkvt-short-curriculum', '--stage-tail', '50', '--attention-control', 'norm_softmax', '--attention-warmup-epochs', '6',
            '--mkvt-paired-queries', '--no-progress', '--eval-language', '--save-dir', str(save), '--wandb-name', 'tiny', '--exit-after-epoch', '7']
    result = subprocess.run([sys.executable, '-m', 'needle_task.train', *argv], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 75, result.stderr[-2000:]
    ck = torch.load(save / 'tiny.resume.pt', map_location='cpu', weights_only=False)
    assert ck['epoch'] == 7 and ck['loop']['cur'][0] == 3 and ck['args']['lr_hold_epochs'] == 3
    lines = [l for l in result.stdout.splitlines() if l.startswith('epoch=')]
    assert len(lines) == 7 and result.stdout.count('language_loss=') == 7
    result = subprocess.run([sys.executable, '-m', 'needle_task.train', *argv[:-2], '--exit-after-epoch', '8'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 75 and '[resume]' in result.stdout, result.stderr[-2000:]
