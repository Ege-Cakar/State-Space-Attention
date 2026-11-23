"""Hard-mode loss and task evaluation with explicit, non-interchangeable metrics."""
import argparse
from contextlib import nullcontext, ExitStack
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

from .data import ExampleCorpus, TokenCorpus, atomic_json, file_hash
from .config import fingerprint


METRICS = ('mkvt_answer_exact', 'mqar_query_accuracy', 'khop_whole_sequence_exact',
           'ruler_string_match_all', 'ruler_string_match_part',
           'cued_recall_exact', 'selective_memory_exact')
EXACT_METRICS = {'mkvt_answer_exact', 'khop_whole_sequence_exact',
                 'cued_recall_exact', 'selective_memory_exact'}
GENERATION_LENGTHS = ('fixed', 'reference_length')


GENERATION_STRATEGIES = ('auto', 'full_prefix_recompute', 'cached_verified', 'kv_cache')
LEGACY_STRATEGIES = ('cached',)  # unverified K/V cache, called only by the Oct 13 parity probes (r1/r2)


def resolve_generation_strategy(model, metric, requested='auto'):
    """Resolve the public policy without changing the model or numerical path."""
    if requested not in GENERATION_STRATEGIES + LEGACY_STRATEGIES:
        raise ValueError('Unknown generation strategy')
    if metric not in METRICS:
        raise ValueError('Unknown evaluation metric')
    if requested == 'cached':
        return 'teacher_forced_next_token' if metric == 'mqar_query_accuracy' else 'cached'
    if requested == 'kv_cache':  # opt-in only: 'auto' never selects it
        from .models import LocalLM, OfficialLM
        if metric == 'mqar_query_accuracy' or not (type(model) is OfficialLM or (
                type(model) is LocalLM and model.architecture == 'transformer')):
            raise ValueError('KV-cache decoding covers generated tasks on Transformers and official GDN/HOLA')
        return 'kv_cache'
    supported = False
    if metric != 'mqar_query_accuracy':
        from .models import LocalLM
        if type(model) is LocalLM and model.architecture == 'ssa':
            from .cached_decode import CachedDecoder
            try:
                CachedDecoder(model)
                supported = True
            except ValueError:
                pass
    if requested == 'cached_verified' and not supported:
        raise ValueError('Verified caching requires a supported native SSA generated task')
    if metric == 'mqar_query_accuracy':
        return 'teacher_forced_next_token'
    return ('cached_verified' if requested == 'cached_verified' or
            (requested == 'auto' and supported) else 'full_prefix_recompute')


def evaluation_runtime(device, precision):
    """Snapshot hardware and numerical settings without changing execution policy."""
    cuda = torch.device(device).type == 'cuda'
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    return dict(
        device_type=torch.device(device).type, precision=precision,
        device_name=torch.cuda.get_device_name(device) if cuda else None,
        cuda_capability=list(torch.cuda.get_device_capability(device)) if cuda else None,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cuda_matmul={name: getattr(matmul, name, None) for name in (
            'allow_tf32', 'allow_bf16_reduced_precision_reduction',
            'allow_fp16_reduced_precision_reduction')},
        cudnn=dict(version=cudnn.version(), allow_tf32=cudnn.allow_tf32,
                   enabled=cudnn.enabled, benchmark=cudnn.benchmark,
                   deterministic=cudnn.deterministic),
        sdpa={name: getattr(torch.backends.cuda, name + '_sdp_enabled', lambda: None)()
              for name in ('flash', 'mem_efficient', 'math', 'cudnn')},
        sdpa_math_reduced_precision=getattr(torch.backends.cuda,
            'fp16_bf16_reduction_math_sdp_allowed', lambda: None)(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        cpu_threads=torch.get_num_threads(), cpu_interop_threads=torch.get_num_interop_threads())


def load_checkpoint_model(path, *, device='cpu', context_limit=None):
    """Instantiate exactly the saved model configuration and strictly restore its weights."""
    # Checkpoint publication replaces the path atomically; pin one opened inode.
    with Path(path).open('rb') as source:
        checkpoint = torch.load(source, map_location='cpu', weights_only=False)
        source.seek(0)
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    required = {'config', 'model', 'step', 'tokens', 'identity', 'provenance'}
    if not isinstance(checkpoint, dict) or not required <= checkpoint.keys():
        raise ValueError(f'Checkpoint needs fields: {sorted(required)}')
    try:
        config = checkpoint['config']['model']
    except (KeyError, TypeError) as error:
        raise ValueError("Checkpoint config needs a 'model' mapping") from error
    from .models import make_model
    model = make_model(config)
    model.load_state_dict(checkpoint['model'], strict=True)
    precision = checkpoint['config'].get('precision', 'float32')
    if precision not in {'float32', 'bfloat16'}:
        raise ValueError(f'Unsupported evaluation precision: {precision!r}')
    target_device = torch.device(device)
    if precision == 'bfloat16' and target_device.type != 'cuda':
        raise ValueError('bfloat16 checkpoint evaluation requires CUDA')
    if precision == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise ValueError('bfloat16 checkpoint evaluation requires supported CUDA hardware')
    model.evaluation_precision = precision
    model.evaluation_checkpoint_sha256 = digest
    if context_limit is not None:
        if not isinstance(context_limit, int) or context_limit < 2:
            raise ValueError('Evaluation context_limit must be an integer of at least two')
        reader = config.get('reader', {})
        field = 'max_seq_len' if 'max_seq_len' in reader else 'max_position_embeddings'
        if field not in reader:
            raise ValueError('Model configuration has no overridable context cap')
        if hasattr(model.reader, 'cfg'):
            model.reader.cfg = replace(model.reader.cfg, **{field: context_limit})
        elif hasattr(model.reader, 'config'):
            setattr(model.reader.config, field, context_limit)
        else:
            raise ValueError('Loaded model exposes no overridable context cap')
        model.evaluation_context_override = {
            'field': field, 'checkpoint': reader[field], 'evaluation': context_limit}
    return model.to(device), checkpoint


def checkpoint_report(path, checkpoint, model):
    """Return the immutable checkpoint and source identity used by this evaluation."""
    provenance = checkpoint['provenance']
    return {'path': str(Path(path).resolve()), 'sha256': model.evaluation_checkpoint_sha256,
            'identity': checkpoint['identity'], 'step': checkpoint['step'],
            'tokens': checkpoint['tokens'], 'source': provenance.get('source'),
            'provenance': provenance, 'precision': model.evaluation_precision,
            'context_override': getattr(model, 'evaluation_context_override', None)}


def _forward(model, input_ids, mask):
    precision = getattr(model, 'evaluation_precision', 'float32')
    if precision == 'bfloat16' and input_ids.device.type != 'cuda':
        raise ValueError('bfloat16 evaluation requires CUDA inputs')
    context = (torch.autocast('cuda', dtype=torch.bfloat16)
               if precision == 'bfloat16' else nullcontext())
    with context:
        return model(input_ids, attention_mask=mask.bool(), phase=None, grad_checkpoint=False)


def heldout_nll(model, corpus, *, batch_rows, context, device, journal=None, kv_eviction=None):
    """Return summed causal NLL, shifted target count, and their perplexity. kv_eviction='learned_cap576' scores each
    row with the DCP/DMS streaming decoder under the cap (kv_learned_eviction) and reports its cache statistics."""
    if not isinstance(corpus, TokenCorpus) or isinstance(corpus, ExampleCorpus):
        raise TypeError('heldout_nll requires an LM TokenCorpus')
    if batch_rows < 1 or context < 2:
        raise ValueError('batch_rows must be positive and context must be at least two')
    capacity = batch_rows * context
    offset = targets = 0
    caches = []
    if kv_eviction is not None:
        from .kv_learned_eviction import POLICY, learned_forward
        if kv_eviction != POLICY:
            raise ValueError('Held-out loss supports only the learned-eviction cap policy')
    nll = 0.0
    if journal is not None and journal.total != math.ceil(len(corpus.tokens)/capacity):
        raise ValueError('Journal batch count differs from language corpus')
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            while offset < len(corpus.tokens):
                count = min(capacity, len(corpus.tokens) - offset)
                index = offset // capacity
                if journal is not None and index < len(journal.records):
                    record = journal.records[index]
                    keys = {'index','offset','count','nll','targets'} | ({'caches'} if kv_eviction is not None else set())
                    if (set(record) != keys
                            or record['offset'] != offset or record['count'] != count
                            or record['targets'] != count-math.ceil(count/context)
                            or type(record['nll']) not in (int,float)
                            or not math.isfinite(record['nll']) or record['nll'] < 0):
                        raise ValueError('Invalid saved language batch')
                    batch_nll,batch_targets = record['nll'],record['targets']
                    caches.extend(record.get('caches', []))
                else:
                    batch_caches = []
                    ids, labels, mask = corpus.batch(offset,batch_rows,context,count)
                    ids, labels, mask = (value.to(device) for value in (ids,labels,mask))
                    if kv_eviction is None:
                        logits = _forward(model,ids,mask).float()
                    else:                         # rows are left-aligned; padding positions get no target
                        logits = torch.zeros(*ids.shape, model.reader.cfg.vocab_size, device=ids.device)
                        for i in range(ids.size(0)):
                            n = int(mask[i].sum())
                            if n:
                                row, cache = learned_forward(model, ids[i:i+1, :n]); batch_caches.append(cache['end'])
                                logits[i, :n] = row[0].float()
                    shifted = labels[:,1:]
                    batch_targets = int((shifted != -100).sum())
                    batch_nll = float(F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),
                        shifted.reshape(-1),ignore_index=-100,reduction='sum'))
                    if journal is not None:
                        journal.append(dict(index=index,offset=offset,count=count,nll=batch_nll,targets=batch_targets,
                                            **({'caches': batch_caches} if kv_eviction is not None else {})))
                    caches.extend(batch_caches)
                nll += batch_nll; targets += batch_targets
                offset += count
    finally:
        model.train(was_training)
    if not targets:
        raise ValueError('Held-out corpus has no causal loss targets')
    return {'nll': nll, 'targets': targets, 'perplexity': math.exp(nll / targets),
            'protocol': {'batch_rows': batch_rows, 'context': context},
            **({'kv_eviction': kv_eviction, 'cache': summarize_caches(caches)} if kv_eviction is not None else {}),
            'corpus_identity': corpus.identity}


def summarize_caches(rows):
    """Learned-eviction cache statistics over rows (kv_learned_eviction.stats); rows resumed from a journal written
    before statistics existed are not counted."""
    rows = [r for r in rows if r]
    if not rows:
        return dict(rows=0)
    mean = lambda k: sum(r[k] for r in rows) / len(rows)
    return dict(rows=len(rows), rule_mean=mean('rule_mean'), rule_max=max(r['rule_max'] for r in rows),
                kept_mean=mean('kept_mean'), kept_max=max(r['kept_max'] for r in rows),
                rule_peak=max(r['rule_peak'] for r in rows), cap_removals=sum(r['cap_removals'] for r in rows),
                rows_with_cap_removals=sum(r['cap_removals'] > 0 for r in rows))


def greedy_generate(model, input_ids, *, max_new_tokens, context_limit, device,
                    attention_mask=None):
    """Generate by exact full-prefix recomputation; this is not an allocation benchmark."""
    if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError('max_new_tokens must be a positive integer')
    if not isinstance(context_limit, int) or context_limit < 1:
        raise ValueError('context_limit must be a positive integer')
    sequences = torch.as_tensor(input_ids, dtype=torch.long, device=device)
    if sequences.ndim == 1:
        sequences = sequences[None]
    if sequences.ndim != 2 or not sequences.shape[1]:
        raise ValueError('input_ids must be a nonempty rank-two batch')
    if sequences.shape[1] + max_new_tokens > context_limit:
        raise ValueError('Prompt plus requested generation exceeds context_limit; truncation is forbidden')
    if attention_mask is None:
        mask = torch.ones_like(sequences, dtype=torch.bool)
    else:
        mask = torch.as_tensor(attention_mask, dtype=torch.bool, device=device)
        if mask.shape != sequences.shape or not mask.all():
            raise ValueError('Generic generation currently requires unpadded, fully valid prompts')
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                token = _forward(model, sequences, mask)[:, -1].argmax(-1, keepdim=True)
                sequences = torch.cat((sequences, token), 1)
                mask = torch.cat((mask, torch.ones(mask.shape[0], 1, dtype=torch.bool,
                                                   device=mask.device)), 1)
    finally:
        model.train(was_training)
    return {'sequences': sequences, 'strategy': 'full_prefix_recompute',
            'demonstrates_bounded_inference_allocation': False}


def _same_length(predictions, references):
    if not isinstance(predictions, list) or not predictions or len(predictions) != len(references):
        raise ValueError('Predictions and references must be nonempty lists of equal length')


def score_predictions(metric, predictions, references, *, query_indices=None):
    """Score one explicitly named task protocol; RULER scores use official percentages."""
    if metric not in METRICS:
        raise ValueError(f'Unknown metric {metric!r}; choose one of {METRICS}')
    _same_length(predictions, references)
    if metric.startswith('ruler_'):
        scores = []
        for prediction, answers in zip(predictions, references):
            if not isinstance(prediction, str) or not isinstance(answers, list) or not answers:
                raise ValueError('RULER expects string predictions and nonempty answer lists')
            if any(not isinstance(answer, str) or not answer for answer in answers):
                raise ValueError('RULER answers must be nonempty strings')
            matches = [answer.lower() in prediction.lower() for answer in answers]
            scores.append(any(matches) if metric.endswith('_part') else sum(matches) / len(matches))
        return round(100 * sum(scores) / len(scores), 2)
    if metric in EXACT_METRICS:
        return sum(prediction == reference for prediction, reference
                   in zip(predictions, references)) / len(predictions)
    if not isinstance(query_indices, list) or len(query_indices) != len(predictions):
        raise ValueError('mqar_query_accuracy requires query_indices for every example')
    correct = total = 0
    for prediction, reference, indices in zip(predictions, references, query_indices):
        if (not isinstance(indices, list) or not indices or len(set(indices)) != len(indices)
                or any(type(index) is not int or index <= 0
                       or index >= len(prediction) or index >= len(reference) for index in indices)):
            raise ValueError('Invalid query index for MQAR prediction/reference')
        correct += sum(prediction[index] == reference[index] for index in indices)
        total += len(indices)
    return correct / total


def _records(corpus):
    info = corpus.manifest.get('records')
    if not isinstance(info, dict):
        raise ValueError('Prepared task corpus has no records.jsonl metadata')
    path = corpus.root / info['path']
    if path.stat().st_size != info['bytes'] or file_hash(path) != info['sha256']:
        raise ValueError('Prepared task record size/hash mismatch')
    from .prepare import _jsonl
    rows = list(_jsonl(path))
    if len(rows) != corpus.manifest['examples']:
        raise ValueError('Prepared task record count mismatch')
    return rows


def _load_tokenizer(manifest):
    identity = manifest['provenance']['tokenizer']
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(identity['name'], revision=identity['revision'])


def evaluate_prepared(model, root, *, metric, max_new_tokens, context_limit, device,
                      tokenizer=None, skip_special_tokens=None, generation_length=None,
                      expected_data_identity=None, generation_strategy='auto', journal=None,
                      row_start=0, row_stop=None, include_predictions=False, kv_eviction=None):
    """Evaluate a prepared task corpus by its explicitly selected metric.

    kv_eviction: decode and teacher-force a full-attention Transformer under a training-free KV eviction
    policy (needle_task.slm.kv_evict, kv_evict_paper, kv_compact_am, kv_learned_eviction).

    row_start/row_stop select a contiguous shard of the canonical rows (journal records are
    indexed relative to row_start); include_predictions adds per-row predictions to the result.
    """
    if type(context_limit) is not int or context_limit < 1:
        raise ValueError('context_limit must be a positive integer')
    corpus = ExampleCorpus(root, verify=True)
    if expected_data_identity is not None and corpus.identity != expected_data_identity:
        raise ValueError('Evaluation data identity differs from the expected corpus')
    rows = _records(corpus)
    report_rows = row_start != 0 or row_stop is not None or include_predictions
    row_stop = len(rows) if row_stop is None else row_stop
    if (type(row_start) is not int or type(row_stop) is not int
            or not 0 <= row_start < row_stop <= len(rows)):
        raise ValueError('row range must be nonempty and within the canonical corpus')
    if type(include_predictions) is not bool:
        raise ValueError('include_predictions must be a boolean')
    expected = corpus.manifest['provenance'].get('ruler_metric')
    if expected is not None and metric != expected:
        raise ValueError(f'Official RULER task requires metric {expected!r}, not {metric!r}')
    if metric in EXACT_METRICS and generation_length != 'reference_length':
        raise ValueError('MKVT and k-hop exact metrics require generation_length=reference_length')
    if (metric.startswith('ruler_') or metric == 'mqar_query_accuracy') and generation_length != 'fixed':
        raise ValueError('RULER and MQAR metrics require generation_length=fixed')
    if metric.startswith('ruler_') and (not isinstance(max_new_tokens, int)
                                        or max_new_tokens < 1):
        raise ValueError('RULER fixed-max generation requires positive max_new_tokens')
    if metric.startswith('ruler_'):
        if not isinstance(skip_special_tokens, bool):
            raise ValueError('RULER decoding requires explicit skip_special_tokens policy')
        tokenizer = tokenizer or _load_tokenizer(corpus.manifest)
    generation_policy = generation_strategy
    generation_strategy = resolve_generation_strategy(model, metric, generation_policy)
    generate = greedy_generate
    if generation_strategy == 'cached_verified':
        from .cached_decode import verified_cached_greedy_generate
        generate = verified_cached_greedy_generate
    if generation_strategy == 'cached':
        from .cached_decode import cached_greedy_generate
        generate = cached_greedy_generate
    if generation_strategy == 'kv_cache':
        from .kv_cache import kv_cache_greedy_generate
        generate = kv_cache_greedy_generate
    if kv_eviction is not None:
        from functools import partial
        from .kv_evict import eviction_settings, evicting_forward, evicting_greedy_generate
        generate = partial(evicting_greedy_generate, policy=kv_eviction)
        generation_strategy = 'kv_eviction_' + kv_eviction
    if journal is not None and journal.total != row_stop - row_start:
        raise ValueError('Journal example count differs from corpus')
    counts = dict.fromkeys(('native_verification_calls', 'native_prefill_calls',
                            'draft_mismatches', 'drafted_tokens_per_row'), 0)
    verified = generation_strategy == 'cached_verified'
    from .kv_learned_eviction import POLICY as LEARNED
    learned = kv_eviction == LEARNED; caches = []      # DCP/DMS: per-row cache statistics
    predictions, references, indices = [], [], []
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        for number, (a, b) in enumerate(zip(corpus.offsets[:-1], corpus.offsets[1:])):
            if not row_start <= number < row_stop:
                continue
            slot = number - row_start
            a, b = int(a), int(b)
            raw = corpus.tokens[a:b].astype('int64').tolist()
            labels = corpus.labels[a:b].tolist()
            row = rows[number]; query = None
            if metric == 'mqar_query_accuracy':
                if len(raw) > context_limit:
                    raise ValueError('MQAR example exceeds context_limit; truncation is forbidden')
                query = row.get('query_indices')
                score_predictions(metric,[raw],[raw],query_indices=[query])
                reference = list(raw)
                for index in query:
                    if index == 0 or labels[index] == -100:
                        raise ValueError('Each MQAR query index must name a supervised next-token target')
                    reference[index] = labels[index]
            elif metric in EXACT_METRICS:
                targets = [i for i,label in enumerate(labels) if label != -100]
                if not targets or targets != list(range(targets[0],len(labels))):
                    raise ValueError('Exact-generation labels must form one contiguous target suffix')
                prompt_length = targets[0]
                if row.get('prompt_length') != prompt_length:
                    raise ValueError('Prepared prompt_length disagrees with supervised labels')
                reference = labels[prompt_length:]; count = len(reference)
                if type(max_new_tokens) is not int or not 0 < count <= max_new_tokens:
                    raise ValueError('Reference length exceeds the explicit max_new_tokens budget')
            else:
                prompt_length = row.get('prompt_length')
                if not isinstance(prompt_length,int) or not 0 < prompt_length < len(raw):
                    raise ValueError('Each generated task row needs an in-range prompt_length')
                reference = row['outputs'] if metric.startswith('ruler_') else raw[prompt_length:]
                count = max_new_tokens
            if metric != 'mqar_query_accuracy' and prompt_length + count > context_limit:
                raise ValueError('Prompt plus requested generation exceeds context_limit; truncation is forbidden')
            if journal is not None and slot < len(journal.records):
                record = journal.records[slot]
                if (set(record) != ({'index','prediction','reference','query_indices'} |
                                    ({'verification'} if verified else set()) | ({'cache'} if learned else set()))
                        or record['reference'] != reference or record['query_indices'] != query):
                    raise ValueError('Journal reference or query indices differ from prepared data')
                predicted = record['prediction']
                verification = record.get('verification', {})
                cache = record.get('cache')
            else:
                verification = {}; cache = None
                ids = torch.tensor(raw,device=device)[None]
                if metric == 'mqar_query_accuracy':
                    with torch.no_grad():
                        if learned:
                            from .kv_learned_eviction import learned_forward
                            logits, cache = learned_forward(model, ids)
                        else:
                            logits = (evicting_forward(model, ids, kv_eviction, context_limit=context_limit) if kv_eviction is not None
                                      else _forward(model,ids,torch.ones_like(ids,dtype=torch.bool)))
                    predicted = list(raw)
                    for index in query:predicted[index] = int(logits[0,index-1].argmax())
                else:
                    question = {}                 # Attention Matching compacts only the context before the question
                    if kv_eviction is not None and kv_eviction.startswith('am_'):
                        from .kv_compact_am import context_length
                        question = dict(context_length=context_length(row, raw[:prompt_length], tokenizer))
                    generated = generate(model,ids[:,:prompt_length],max_new_tokens=count,
                        context_limit=context_limit,device=device,**question)
                    if verified:
                        verification = {key: generated[key] for key in counts}
                    cache = generated.get('cache')
                    suffix = generated['sequences'][0, prompt_length:].tolist()
                    predicted = (tokenizer.decode(suffix,skip_special_tokens=skip_special_tokens)
                                 if metric.startswith('ruler_') else suffix)
                if journal is not None:
                    journal.append(dict(index=slot,prediction=predicted,reference=reference,
                        query_indices=query, **({'verification': verification} if verified else {}),
                        **({'cache': cache} if learned else {})))
            if verified:
                if (set(verification) != set(counts) or
                        any(type(value) is not int or value < 0 for value in verification.values())):
                    raise ValueError('Invalid saved verification counts')
                for key in counts:
                    counts[key] += verification[key]
            predictions.append(predicted); references.append(reference); indices.append(query)
            if learned:
                caches.append(cache)
    finally:
        for module, training in modes:
            module.training = training
    score = score_predictions(metric, predictions, references,
                              query_indices=indices if metric == 'mqar_query_accuracy' else None)
    strategy = ('teacher_forced_next_token' if metric == 'mqar_query_accuracy'
                else generation_strategy)
    result = {'metric': metric, 'score': score,
            'score_scale': 'percent' if metric.startswith('ruler_') else 'fraction',
            'examples': len(predictions),
            'generation_strategy': strategy,
            'generation_policy': generation_policy,
            **({'verification': dict(method='native_same_padded_shape_argmax', **counts)}
               if verified else {}),
            'generation_length': generation_length,
            **({'kv_eviction': eviction_settings(kv_eviction)} if kv_eviction is not None else {}),
            **({'cache': {part: summarize_caches([c.get(part) for c in caches]) for part in ('prompt', 'end')}}
               if learned else {}),
            'protocol': dict(max_new_tokens=max_new_tokens, context_limit=context_limit,
                             generation_length=generation_length, skip_special_tokens=skip_special_tokens),
            'demonstrates_bounded_inference_allocation': False,
            'data_identity': corpus.identity}
    if report_rows:
        result.update(row_start=row_start, row_stop=row_stop, total_examples=len(rows),
                      partial=row_start != 0 or row_stop != len(rows))
    if include_predictions:
        result['predictions'] = [dict(index=row_start + offset, prediction=prediction,
            reference=reference, query_indices=query)
            for offset, (prediction, reference, query) in enumerate(zip(predictions, references, indices))]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    loss = commands.add_parser('loss')
    loss.add_argument('--checkpoint', type=Path, required=True)
    loss.add_argument('--corpus', type=Path, required=True)
    loss.add_argument('--batch-rows', type=int, required=True)
    loss.add_argument('--context', type=int, required=True)
    loss.add_argument('--device', required=True)
    task = commands.add_parser('task')
    task.add_argument('--checkpoint', type=Path, required=True)
    task.add_argument('--data', type=Path, required=True)
    task.add_argument('--metric', choices=METRICS, required=True)
    task.add_argument('--max-new-tokens', type=int)
    task.add_argument('--context-limit', type=int, required=True)
    task.add_argument('--generation-length', choices=GENERATION_LENGTHS, required=True)
    task.add_argument('--device', required=True)
    task.add_argument('--generation-strategy',choices=GENERATION_STRATEGIES,default='auto')
    task.add_argument('--row-start', type=int, default=0)
    task.add_argument('--row-stop', type=int)
    task.add_argument('--include-predictions', action='store_true')
    task.add_argument('--skip-special-tokens', action=argparse.BooleanOptionalAction, default=None)
    task.add_argument('--kv-eviction', choices=('full', 'streaming_llm', 'h2o', 'tova', 'snapkv', 'h2o_paper', 'tova_paper',
        'am_highest_attention_append', 'am_highest_attention_reserve', 'am_omp_append', 'am_omp_reserve',
        'learned_cap576'))
    loss.add_argument('--kv-eviction', choices=('learned_cap576',))
    for command in (loss, task):
        command.add_argument('--output', type=Path)
        progress = command.add_mutually_exclusive_group()
        progress.add_argument('--journal',type=Path)
        progress.add_argument('--no-progress',action='store_true')
        command.add_argument('--expected-config-identity')
        command.add_argument('--expected-step', type=int)
        command.add_argument('--expected-data-identity')
        command.add_argument('--expected-parent-sha256')
        command.add_argument('--expected-training-corpus-identity')
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        raise FileExistsError(f'Evaluation output already exists: {args.output}')
    from .train import source_identity
    evaluator = dict(source_identity(), device=args.device)
    context = args.context if args.command == 'loss' else args.context_limit
    model, checkpoint = load_checkpoint_model(args.checkpoint, device=args.device,
                                              context_limit=context)
    if (args.expected_config_identity is not None
            and fingerprint(checkpoint['config']) != args.expected_config_identity):
        raise ValueError('Checkpoint config identity differs from the expected configuration')
    if args.expected_step is not None and checkpoint['step'] != args.expected_step:
        raise ValueError('Checkpoint step differs from the expected step')
    provenance = checkpoint['provenance']
    if (args.expected_parent_sha256 is not None
            and (provenance.get('parent') or {}).get('sha256') != args.expected_parent_sha256):
        raise ValueError('Checkpoint parent differs from the expected pretrained parent')
    if (args.expected_training_corpus_identity is not None
            and provenance.get('corpus') != args.expected_training_corpus_identity):
        raise ValueError('Checkpoint training corpus differs from the expected corpus')
    runtime = evaluation_runtime(args.device, model.evaluation_precision)
    resolved_strategy = (resolve_generation_strategy(model, args.metric, args.generation_strategy)
                         if args.command == 'task' else None)
    journal_path = args.journal
    if not args.no_progress and journal_path is None and args.output is not None:
        journal_path = Path(str(args.output)+'.journal.jsonl')
    with ExitStack() as stack:
        journal = None
        if journal_path is not None:
            from .eval_journal import EvaluationJournal
            data = (TokenCorpus if args.command == 'loss' else ExampleCorpus)(
                args.corpus if args.command == 'loss' else args.data,verify=True)
            protocol = (dict(batch_rows=args.batch_rows,context=args.context) if args.command == 'loss' else
                dict(metric=args.metric,max_new_tokens=args.max_new_tokens,context_limit=args.context_limit,
                     generation_length=args.generation_length,skip_special_tokens=args.skip_special_tokens,
                     generation_strategy=resolved_strategy,generation_policy=args.generation_strategy))
            if args.kv_eviction is not None:
                protocol['kv_eviction'] = args.kv_eviction     # its own journal identity
            total = (math.ceil(len(data.tokens)/(args.batch_rows*args.context)) if args.command == 'loss'
                     else data.manifest['examples'])
            if args.command == 'task' and (args.row_start != 0 or args.row_stop is not None):
                stop = total if args.row_stop is None else args.row_stop
                protocol.update(row_start=args.row_start, row_stop=stop)  # a shard has its own journal identity
                total = stop - args.row_start
            identity = dict(checkpoint_sha256=model.evaluation_checkpoint_sha256,
                checkpoint_config=fingerprint(checkpoint['config']),data_identity=data.identity,
                protocol=protocol,evaluator_identity=fingerprint(evaluator),runtime=runtime)
            journal = stack.enter_context(EvaluationJournal(journal_path,identity,total))
        if args.command == 'loss':
            corpus = TokenCorpus(args.corpus, verify=True)
            if args.expected_data_identity is not None and corpus.identity != args.expected_data_identity:
                raise ValueError('Evaluation data identity differs from the expected corpus')
            result = heldout_nll(model, corpus,
                                 batch_rows=args.batch_rows, context=args.context,
                                 device=args.device,journal=journal,kv_eviction=args.kv_eviction)
        else:
            result = evaluate_prepared(model, args.data, metric=args.metric,
                max_new_tokens=args.max_new_tokens, context_limit=args.context_limit,
                device=args.device, skip_special_tokens=args.skip_special_tokens,
                generation_length=args.generation_length, expected_data_identity=args.expected_data_identity,
                generation_strategy=args.generation_strategy,journal=journal,
                row_start=args.row_start, row_stop=args.row_stop,
                include_predictions=args.include_predictions, kv_eviction=args.kv_eviction)
        result['checkpoint'] = checkpoint_report(args.checkpoint, checkpoint, model)
        result['evaluator'] = evaluator
        result['runtime'] = runtime
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            # Publish a complete JSON atomically, refusing even a concurrent overwrite.
            with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
                staged = Path(temporary)/'result.json'
                atomic_json(staged, result)
                os.link(staged, args.output)
                descriptor = os.open(args.output.parent, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        if journal is not None:journal.finalize()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
