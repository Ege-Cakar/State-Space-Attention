"""Explicit, append-only matched data preparation from the frozen pilot sources."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import runpy
import subprocess
import sys
import unicodedata

RECIPE_ID = 'scorer-recipe-matched-data-s100-20260927-v1'
MODES = ('all-fresh', 'original-prefix')


def digest(text):
    text = ' '.join(unicodedata.normalize('NFKC', text).lower().split())
    return hashlib.sha256(text.encode()).hexdigest()


def budget(recipe, mode):
    from needle_task.slm.posttrain_data import cells
    if mode not in MODES:
        raise ValueError('An explicit all-fresh or original-prefix data mode is required')
    result = [dict(c, fresh_count=c['count']*(4 if mode == 'all-fresh' else 3), final_count=4*c['count'])
              for c in cells(recipe)]
    counts = Counter()
    for cell in result:
        counts[cell['task']] += cell['count']
    expected = dict.fromkeys(recipe['data']['ruler']['tasks'], 1920)
    expected.update(mkvt=24960, mqar=24960, khop=24960)
    if dict(counts) != expected or len(result) != 56 or len(expected) != 16:
        raise ValueError('Expected the complete original 99,840-example pilot distribution')
    return dict(mode=mode, seed=100, examples=399360, original_examples=0 if mode == 'all-fresh' else 99840,
                fresh_examples=399360 if mode == 'all-fresh' else 299520, cells=result,
                segment_examples=[39936, 59904, 299520] if mode == 'all-fresh' else [99840, 299520])


def segment_order(cells, mode):
    if mode not in MODES:
        raise ValueError('An explicit data mode is required')
    segments = [[], [], []] if mode == 'all-fresh' else [[]]
    rng = random.Random(100)
    for source, cell in enumerate(cells):
        n = cell['count']
        if n % 5:
            raise ValueError('Every original cell must permit an exact 40/60 split')
        indices = list(range(cell['fresh_count'])); rng.shuffle(indices)
        cuts = [0, 2*n//5, n, 4*n] if mode == 'all-fresh' else [0, 3*n]
        if len(indices) != cuts[-1]:
            raise ValueError('Fresh cell count differs from the selected mode')
        for segment, a, b in zip(segments, cuts, cuts[1:]):
            segment.extend((source, i) for i in indices[a:b])
    for segment in segments:
        rng.shuffle(segment)
    return segments


def prompt_key(row):
    if row['task'] == 'mqar':
        return hashlib.sha256(json.dumps(row['input_ids'], separators=(',', ':')).encode()).hexdigest()
    prompt = row.get('training_prompt', row.get('prompt', row.get('input')))
    if not isinstance(prompt, str):
        raise ValueError('Missing prompt for duplicate detection')
    prefix = row.get('answer_prefix', '')
    return digest(prompt if not prefix or prompt.endswith(prefix) else prompt+prefix)


class Novelty:
    """QA questions may repeat within train; synthetic cases and prompts may not."""
    def __init__(self):
        self.cases, self.prompts, self.heldout_ids = set(), set(), set()
        self.heldout_questions = set()
        self.documents = defaultdict(set)
        self.qa_questions = Counter()
        self.fresh_questions = Counter(); self.prior_questions_reused = set(); self.fresh_documents = set()
        self.accepted = Counter()

    def add(self, row, *, split):
        task = row['task']; key = (task, row['case_id'])
        self.cases.add(key); self.prompts.add(prompt_key(row))
        if task.startswith('qa_'):
            self.documents[split].update(row['source_documents'])
            if split == 'train':
                self.qa_questions[key] += 1
            else:
                self.heldout_questions.add(key)
                self.heldout_ids.add((task, str(row.get('source_question_id', row['id']))))

    def accept(self, row):
        task = row['task']; key = (task, row['case_id'])
        if prompt_key(row) in self.prompts:
            return False
        if task.startswith('qa_'):
            if key in self.heldout_questions or (task, str(row.get('source_question_id', row['id']))) in self.heldout_ids:
                return False
            if key in self.qa_questions and key not in self.fresh_questions:
                self.prior_questions_reused.add(key)
            self.fresh_questions[key] += 1
            self.fresh_documents.update(row['source_documents'])
        elif key in self.cases:
            return False
        self.add(row, split='train'); self.accepted[task] += 1
        return True

    def report(self):
        return dict(new_examples=dict(self.accepted), qa_distinct_training_questions=len(self.qa_questions),
                    qa_training_question_uses=sum(self.qa_questions.values()),
                    fresh_qa_question_uses=sum(self.fresh_questions.values()),
                    fresh_qa_distinct_questions=len(self.fresh_questions),
                    fresh_qa_questions_already_in_original_train=len(self.prior_questions_reused),
                    fresh_qa_shared_gold_documents={s: len(self.fresh_documents & self.documents[s])
                                                    for s in ('validation', 'test')},
                    qa_shared_gold_documents={s: len(self.documents['train'] & self.documents[s])
                                              for s in ('validation', 'test')},
                    qa_scope='unseen_questions; shared_gold_documents_allowed_as_in_pilot')


def fresh_qa(rows, documents, tokenizer, *, task, count, cap, template, seed,
             blocked_questions, blocked_ids, blocked_prompts):
    from needle_task.slm.posttrain_data import qa_prompt
    pool = sorted((r for r in rows if digest(r['query']) not in blocked_questions and str(r['id']) not in blocked_ids),
                  key=lambda r: hashlib.sha256(f'{seed}|{r["id"]}'.encode()).hexdigest())
    seen = set(blocked_prompts); accepted = 0
    for attempt in range(count*1000 if pool else 0):
        question = pool[attempt % len(pool)]
        if len(tokenizer.encode(question['outputs'][0], add_special_tokens=False)) > 32:
            continue
        try:
            prompt = qa_prompt(question, documents, tokenizer, cap=cap, reserve=32,
                               template=template, seed=seed+attempt)
        except ValueError:
            continue
        row = dict(id=f'{question["id"]}:fresh:{seed}:{attempt}', source_question_id=question['id'],
                   task=task, case_id=digest(question['query']), outputs=question['outputs'], input=prompt,
                   source_documents=[digest(doc) for doc in question['context']])
        key = prompt_key(row)
        if key in seen:
            continue
        seen.add(key); yield row; accepted += 1
        if accepted == count:
            return
    raise ValueError(f'Insufficient novel QA prompts fitting {task}/{cap}: {accepted}/{count}')


def records(corpus):
    """Check the record file without holding long prompts from every cell in RAM."""
    from needle_task.slm.data import file_hash
    info = corpus.manifest['records']; path = corpus.root/info['path']
    if path.stat().st_size != info['bytes'] or file_hash(path) != info['sha256']:
        raise ValueError(f'Records identity changed: {path}')
    count = 0
    with path.open() as handle:
        for line in handle:
            count += 1
            yield json.loads(line)
    if count != corpus.manifest['examples']:
        raise ValueError('Record count differs from corpus manifest')


def write_mixture(sources, output, segments, embedding, *, mode):
    """Use production binaries/metadata, with seekable records and no ID remapping."""
    from needle_task.slm.data import ExampleCorpus
    from needle_task.slm.prepare import _token_row, _write_supervised
    if mode not in MODES:
        raise ValueError('An explicit data mode is required')
    corpora = [ExampleCorpus(s['path'], verify=True) for s in sources]
    if len({str(c.root.resolve()) for c in corpora}) != len(corpora):
        raise ValueError('Duplicate mixture source')
    offsets = []; provenance_sources = []
    for source, corpus in zip(sources, corpora):
        if corpus.identity != source['identity']:
            raise ValueError('Mixture source identity changed')
        original = corpus.manifest['provenance']
        if corpus.manifest['vocab_size'] != embedding['vocab_size']:
            raise ValueError('Mixture vocabulary mismatch')
        if not source['native'] and original.get('embedding_tokenizer', original.get('tokenizer')) != embedding:
            raise ValueError('Mixture tokenizer mismatch')
        for row in records(corpus):
            if source['native'] and row['task'] != 'mqar':
                raise ValueError('Only MQAR may use native IDs')
        positions = []
        with (corpus.root/corpus.manifest['records']['path']).open('rb') as handle:
            while True:
                position = handle.tell()
                if not handle.readline():
                    break
                positions.append(position)
        offsets.append(positions)
        provenance_sources.append(dict(path=str(corpus.root.resolve()), identity=corpus.identity,
            examples=corpus.manifest['examples'], tokenizer=original.get('tokenizer'), split=original.get('split'),
            source_encoding='native-ids' if source['native'] else 'embedding-tokenizer-ids'))
    order = [pair for segment in segments for pair in segment]
    if len(set(order)) != len(order) or len(order) != sum(c.manifest['examples'] for c in corpora):
        raise ValueError('Stored order must visit every source row exactly once')
    if any(not 0 <= s < len(corpora) or not 0 <= i < corpora[s].manifest['examples'] for s, i in order):
        raise ValueError('Stored order refers to an unavailable row')
    native = {str(c.root.resolve()): c.identity for s, c in zip(sources, corpora) if s['native']}
    provenance = dict(format='supervised-mixture', encoding_contract='native-id-identity-v1',
        tokenizer=dict(name='mixed-encodings', revision='native-id-identity-v1', vocab_size=embedding['vocab_size']),
        embedding_tokenizer=dict(embedding), sources=provenance_sources,
        mix_policy=dict(shuffle=True, seed=100, weighting='each_example_once', source_order='explicit',
                        native_id_mapping='identity', native_id_sources=native, data_mode=mode,
                        segment_examples=list(map(len, segments)), order='balanced_segments_with_preserved_optional_prefix'))
    with ExitStack() as stack:
        handles = [stack.enter_context((c.root/c.manifest['records']['path']).open('rb')) for c in corpora]
        def rows():
            for source, index in order:
                corpus = corpora[source]; a, b = map(int, corpus.offsets[index:index+2])
                handles[source].seek(offsets[source][index]); row = json.loads(handles[source].readline())
                example = dict(input_ids=corpus.tokens[a:b], labels=corpus.labels[a:b])
                if sources[source]['native']:
                    _token_row(dict(row, input_ids=example['input_ids'].tolist(), labels=example['labels'].tolist()), embedding['vocab_size'])
                yield example, row
        return _write_supervised(output, rows(), vocab_size=embedding['vocab_size'], provenance=provenance)


def verify_files(specs):
    for spec in specs:
        with Path(spec['path']).open('rb') as handle:
            actual = hashlib.file_digest(handle, 'sha256').hexdigest()
        if actual != spec['sha256']:
            raise ValueError(f'Pinned input changed: {spec["path"]}')


def scan_corpus(corpus, guard, encoded, *, split, fresh=False, cell=None, max_new=0):
    count = 0
    for index, row in enumerate(records(corpus)):
        a, b = map(int, corpus.offsets[index:index+2])
        key = hashlib.sha256(corpus.tokens[a:b].tobytes()).hexdigest()
        if fresh and key in encoded:
            raise ValueError(f'Duplicate encoded example: {corpus.root}/{index}')
        if cell and (row['task'] != cell['task'] or b-a > cell['cap'] or
                     (row['task'] not in ('mkvt', 'mqar', 'khop') and row['prompt_length']+max_new > cell['cap'])):
            raise ValueError(f'Task/context contract changed: {corpus.root}/{index}')
        if fresh:
            if not guard.accept(row):
                raise ValueError(f'Duplicate prompt, synthetic case, or held-out QA question: {corpus.root}/{index}')
        else:
            guard.add(row, split=split)
        encoded.add(key); count += 1
    return count


def training_qa(train, dev, tokenizer, *, task, recipe_id, template):
    from needle_task.slm.posttrain_data import qa_pools, qa_prompt, seed_for
    def eligible(rows):
        for row in rows:
            if len(tokenizer.encode(row['outputs'][0], add_special_tokens=False)) > 32:
                continue
            try:
                qa_prompt(row, [], tokenizer, cap=4096, reserve=32, template=template, seed=0)
            except ValueError:
                continue
            yield row
    return qa_pools(list(eligible(train)), list(eligible(dev)),
                    seed=seed_for(recipe_id, 2701, task, 'questions', 'split'))['train']


def candidates(cell, *, count, seed, tokenizer, documents, ruler, tokenizer_path, output):
    from needle_task.config import DataConfig
    from needle_task.data import _generate_khop
    from needle_task.mqar import generate_mqar
    from needle_task.slm.posttrain_data import mkvt_rows, ruler_case, text_example
    task = cell['task']
    if task == 'mkvt':
        yield from mkvt_rows(tokenizer, documents, count=count, cap=cell['cap'], K=cell['K'], B=cell['B'], seed=seed)
    elif task == 'khop':
        rng = random.Random(seed); cfg = DataConfig(context_length=cell['N'], payload_vocab_size=4, khop_k=(0, 16))
        for index in range(count):
            yield text_example(_generate_khop(cfg, rng), task, index)
    elif task == 'mqar':
        ids, labels, mask, queries = generate_mqar(8192, count, cell['length'], cell['pairs'], seed)
        for index in range(count):
            yield dict(task=task, id=index, case_id=hashlib.sha256(ids[index].numpy().tobytes()).hexdigest(),
                       input_ids=ids[index].tolist(), labels=labels[index].masked_fill(~mask[index], -100).tolist(),
                       query_indices=(queries[index]+1).tolist())
    else:
        import yaml
        ruler = Path(ruler)
        settings = yaml.safe_load((ruler/'scripts/synthetic.yaml').read_text())[task]
        base = runpy.run_path(str(ruler/'scripts/data/synthetic/constants.py'))['TASKS'][settings['task']]
        output = Path(output); output.mkdir(parents=True, exist_ok=False)
        command = [sys.executable, str(ruler/f'scripts/data/synthetic/{settings["task"]}.py'),
            '--save_dir', str(output), '--save_name', 'samples', '--subset', 'train',
            '--tokenizer_path', str(tokenizer_path), '--tokenizer_type', 'hf', '--max_seq_length', str(cell['cap']),
            '--tokens_to_generate', str(base['tokens_to_generate']), '--num_samples', str(count),
            '--random_seed', str(seed), '--template', base['template']+base.get('answer_prefix', '')]
        for key, value in settings['args'].items():
            command += ['--'+key, str(value)]
        with (output/'generation.log').open('x') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=86400)
        with (output/'samples/train.jsonl').open() as handle:
            for line in handle:
                row = json.loads(line)
                yield dict(row, task=task, case_id=ruler_case(row, task))


def readout_counts(tasks, ruler_tasks):
    counts = Counter(); result = {}; examples = 0
    for examples, task in enumerate(tasks, 1):
        counts[task] += 1
        if examples in (39936, 99840, 399360):
            expected = dict.fromkeys(ruler_tasks, examples//52)
            expected.update(dict.fromkeys(('mkvt', 'mqar', 'khop'), examples//4))
            if dict(counts) != expected:
                raise ValueError(f'Stored task counts differ at readout {examples//64}')
            result[str(examples//64)] = dict(counts)
    if examples != 399360:
        raise ValueError('Final readout requires exactly 399,360 examples')
    return result


def pin(path):
    from needle_task.slm.data import file_hash
    path = Path(path).resolve()
    return dict(path=str(path), sha256=file_hash(path))


def corpus_pin(path):
    from needle_task.slm.config import fingerprint
    path = Path(path).resolve(); manifest = json.loads((path/'manifest.json').read_text())
    return dict(path=str(path), identity=fingerprint(manifest), manifest=pin(path/'manifest.json'),
                examples=manifest['examples'])


def verify_ruler(path, expected):
    if (subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip() != expected
            or subprocess.check_output(['git', '-C', str(path), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()):
        raise ValueError('RULER differs from the unchanged pinned pilot generator')


def freeze_plan(args):
    from needle_task.slm.data import atomic_json, file_hash
    recipe = json.loads(args.recipe.read_text()); old = json.loads(args.original_data_manifest.read_text())
    plan = budget(recipe, args.mode)
    if old['recipe_sha256'] != file_hash(args.recipe):
        raise ValueError('Original data recipe changed')
    identity = {key: recipe['tokenization'][key] for key in ('name', 'revision', 'vocab_size')}
    if identity != old['tokenizer'] or args.tokenizer_path.resolve().name != identity['revision']:
        raise ValueError('The original pinned tokenizer snapshot is required')
    verify_ruler(args.ruler, recipe['data']['ruler']['source_commit'])
    files = [pin(p) for p in [args.recipe, args.original_data_manifest, args.stories,
                             *[args.assets/name for name in ('assets_manifest.json', 'qa_1-train.json', 'qa_1-dev.json',
                                                            'qa_2-train.json', 'qa_2-dev.json')]]]
    original_hashes = {Path(path).name: value for path, value in old['source_hashes'].items()}
    for spec in files[2:]:
        if spec['sha256'] != original_hashes[Path(spec['path']).name]:
            raise ValueError(f'Original training source changed: {spec["path"]}')
    essay = pin(args.ruler/'scripts/data/synthetic/json/PaulGrahamEssays.json')
    assets_manifest = json.loads((args.assets/'assets_manifest.json').read_text())
    if essay['sha256'] != assets_manifest['essay_artifact']['sha256']:
        raise ValueError('The pinned RULER essay background changed')
    files += [pin(__file__), essay, *[pin(p) for p in sorted(args.tokenizer_path.iterdir()) if p.is_file()]]
    original_cells = [dict(entry, corpus=corpus_pin(entry['path'])) for entry in old['cells']]
    expected_cells = {(c['task'], c['name']): c for c in plan['cells']}
    seen = set()
    for entry in original_cells:
        c = entry['cell']; key = (c['task'], c['name']); split = entry['split']
        if key not in expected_cells or split not in ('train', 'validation', 'test') or (*key, split) in seen:
            raise ValueError('Original cell layout differs from the pilot recipe')
        if c != {k: v for k, v in expected_cells[key].items() if k not in ('fresh_count', 'final_count')}:
            raise ValueError('Original task/load/context specification changed')
        expected = c['count'] if split == 'train' else 256 if split == 'validation' else 1000 if c['task'] == 'mqar' else 500
        if entry['corpus']['examples'] != expected or entry['examples'] != expected:
            raise ValueError('Original cell example count changed')
        seen.add((*key, split))
    if len(seen) != 168 or len(old['evaluations']) != 112:
        raise ValueError('All original training, validation and test cells are required')
    joint = corpus_pin(old['train'])
    if joint['examples'] != 99840:
        raise ValueError('Original joint prefix must contain exactly 99,840 examples')
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('A new empty data output directory is required')
    output.mkdir(parents=True, exist_ok=True)
    plan.update(id=RECIPE_ID, output=str(output), recipe=recipe, recipe_sha256=file_hash(args.recipe),
        original_data_manifest=pin(args.original_data_manifest), original_cells=original_cells,
        original_joint=joint, parent_joint_identity=joint['identity'], evaluations=old['evaluations'],
        tokenizer=identity, tokenizer_path=str(args.tokenizer_path.resolve()), ruler=str(args.ruler.resolve()),
        assets=str(args.assets.resolve()), stories=str(args.stories.resolve()), input_files=files,
        status='planned; no generated data or duplicate audit claimed')
    atomic_json(output/'data-plan.json', plan)
    return dict(plan=str(output/'data-plan.json'), mode=args.mode, cells=56, **{k: plan[k] for k in ('examples', 'fresh_examples')})


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan['id'] != RECIPE_ID:
        raise ValueError('Unknown data plan/source identity')
    expected = budget(plan['recipe'], plan['mode'])
    if any(plan[key] != value for key, value in expected.items()):
        raise ValueError('Data plan budget changed')
    verify_files(plan['input_files'] + [entry['corpus']['manifest'] for entry in plan['original_cells']]
                 + [plan['original_joint']['manifest']])
    verify_ruler(plan['ruler'], plan['recipe']['data']['ruler']['source_commit'])
    return plan


def original_guard(plan, task=None):
    from needle_task.slm.data import ExampleCorpus
    guard = Novelty(); encoded = set()
    for entry in plan['original_cells']:
        if task is None or entry['cell']['task'] == task:
            corpus = ExampleCorpus(entry['path'], verify=True)
            if corpus.identity != entry['corpus']['identity']:
                raise ValueError('Original corpus identity changed')
            scan_corpus(corpus, guard, encoded, split=entry['split'])
    if guard.qa_questions.keys() & guard.heldout_questions:
        raise ValueError('Original QA train/held-out question overlap')
    if task is None:
        joint = ExampleCorpus(plan['original_joint']['path'], verify=True)
        if joint.identity != plan['parent_joint_identity']:
            raise ValueError('Original joint corpus identity changed')
        for _ in records(joint):
            pass
    return guard, encoded


def completed_cell(root, plan_path):
    from needle_task.slm.data import ExampleCorpus, file_hash
    receipt = json.loads((Path(root)/'receipt.json').read_text())
    if receipt['plan_sha256'] != file_hash(plan_path):
        raise ValueError('Completed cell belongs to another data plan')
    corpus = ExampleCorpus(receipt['path'], verify=True)
    if corpus.identity != receipt['identity']:
        raise ValueError('Completed cell identity changed')
    verify_files([dict(path=str(Path(root)/'train.jsonl'), sha256=receipt['raw_sha256'])])
    for _ in records(corpus):
        pass
    return receipt


def generate_cell(plan_path, index):
    from transformers import AutoTokenizer
    from needle_task.slm.data import ExampleCorpus, atomic_json, file_hash
    from needle_task.slm.posttrain_data import read_qa, seed_for, write_jsonl
    from needle_task.slm.prepare import prepare_ruler_jsonl, prepare_supervised_jsonl
    plan = load_plan(plan_path)
    if not 0 <= index < len(plan['cells']):
        raise ValueError('Cell index must be in 0..55')
    cell = plan['cells'][index]; task = cell['task']; root = Path(plan['output'])/'cells'/f'{task}-{cell["name"]}'
    if (root/'receipt.json').exists():
        return completed_cell(root, plan_path)
    if root.exists():
        raise FileExistsError(f'Incomplete cell requires review before reuse: {root}')
    root.mkdir(parents=True)
    print(json.dumps(dict(cell=index, task=task, load=cell['name'], fresh_examples=cell['fresh_count'], state='generating')), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(plan['tokenizer_path'], local_files_only=True)
    if tokenizer.vocab_size != plan['tokenizer']['vocab_size']:
        raise ValueError('Tokenizer vocabulary changed')
    guard, _ = original_guard(plan, task); documents = None
    seed = seed_for(RECIPE_ID, 100, task, cell['name'], 'fresh')
    prior_seeds = {seed_for(plan['recipe']['id'], base, c['task'], c['name'], 'generate')
                   for c in plan['cells'] for base in (1701, 2701, 3701)}
    if seed in prior_seeds:
        raise ValueError('Fresh seed collides with an original generation seed')
    generation_seeds = [seed]
    if task == 'mkvt':
        unique = {}
        for text in Path(plan['stories']).read_text().split('<|endoftext|>'):
            key = digest(text)
            if text.strip() and 'VAR ' not in text and int(key, 16) % 100 < 80:
                unique.setdefault(key, text.strip())
        documents = list(unique.values())
    if task.startswith('qa_'):
        raw_train, documents = read_qa(Path(plan['assets'])/f'{task}-train.json', task)
        raw_dev, _ = read_qa(Path(plan['assets'])/f'{task}-dev.json', task)
        base = runpy.run_path(str(Path(plan['ruler'])/'scripts/data/synthetic/constants.py'))['TASKS']['qa']
        template = base['template']+base['answer_prefix']
        pool = training_qa(raw_train, raw_dev, tokenizer, task=task, recipe_id=plan['recipe']['id'], template=template)
        rows = fresh_qa(pool, documents, tokenizer, task=task, count=cell['fresh_count'], cap=cell['cap'],
            template=template, seed=seed, blocked_questions={c for t, c in guard.heldout_questions if t == task},
            blocked_ids={i for t, i in guard.heldout_ids if t == task}, blocked_prompts=guard.prompts)
    else:
        def novel_rows():
            accepted = 0
            for batch in range(cell['fresh_count']*4):
                n = min(256 if task in ('mkvt', 'mqar') else cell['fresh_count'], cell['fresh_count']-accepted)
                batch_seed = seed_for(RECIPE_ID, seed, task, cell['name'], f'batch-{batch}')
                if batch_seed in prior_seeds or batch_seed in generation_seeds:
                    raise ValueError('Fresh batch seed collision')
                generation_seeds.append(batch_seed)
                for row in candidates(cell, count=n, seed=batch_seed, tokenizer=tokenizer, documents=documents,
                        ruler=plan['ruler'], tokenizer_path=plan['tokenizer_path'], output=root/f'candidates-{batch}'):
                    if guard.accept(row):
                        yield dict(row, id=f'{task}:{cell["name"]}:{seed}:{accepted}')
                        accepted += 1
                print(json.dumps(dict(cell=index, accepted=accepted, required=cell['fresh_count'])), flush=True)
                if accepted == cell['fresh_count']:
                    return
            raise ValueError('Insufficient novel synthetic examples within the attempt limit')
        rows = novel_rows()
    raw = root/'train.jsonl'; out = root/'prepared'; write_jsonl(raw, rows)
    common = dict(tokenizer_name=plan['tokenizer']['name'], tokenizer_revision=plan['tokenizer']['revision'],
                  tokenizer=tokenizer, prompt_add_special_tokens=False, completion_add_special_tokens=False)
    if task == 'mqar':
        prepare_supervised_jsonl(raw, out, format='tokens', split='train', vocab_size=32000,
            tokenizer_name='atomic-mqar-8192', tokenizer_revision=plan['recipe']['data']['mqar']['upstream_commit'])
    elif task in ('mkvt', 'khop'):
        prepare_supervised_jsonl(raw, out, format='text', split='train', **common)
    else:
        prepare_ruler_jsonl(raw, out, task=task, split='train', completion_format='first' if task.startswith('qa_') else 'delimiter',
                           completion_delimiter=', ', answer_prefix_policy='append', **common)
    corpus = ExampleCorpus(out, verify=True); guard, encoded = original_guard(plan, task)
    max_new = plan['recipe']['evaluation']['ruler']['max_new_tokens'].get(task, 0)
    count = scan_corpus(corpus, guard, encoded, split='train', fresh=True, cell=cell, max_new=max_new)
    if count != cell['fresh_count']:
        raise ValueError('Prepared cell count differs from data plan')
    receipt = dict(index=index, cell=cell, seed=seed, path=str(out.resolve()), identity=corpus.identity,
                   generation_seeds=generation_seeds, plan_sha256=file_hash(plan_path),
                   raw_sha256=file_hash(raw), examples=count, audit=guard.report())
    atomic_json(root/'receipt.json', receipt)
    return receipt


def assemble(plan_path):
    from needle_task.slm.data import ExampleCorpus, atomic_json, file_hash
    plan = load_plan(plan_path); root = Path(plan['output']); guard, encoded = original_guard(plan)
    prior_report = guard.report(); receipts = []; sources = []
    for cell in plan['cells']:
        receipt = completed_cell(root/'cells'/f'{cell["task"]}-{cell["name"]}', plan_path)
        if receipt['cell'] != cell or receipt['examples'] != cell['fresh_count']:
            raise ValueError('Completed cell differs from its plan')
        corpus = ExampleCorpus(receipt['path'], verify=True)
        count = scan_corpus(corpus, guard, encoded, split='train', fresh=True, cell=cell,
                           max_new=plan['recipe']['evaluation']['ruler']['max_new_tokens'].get(cell['task'], 0))
        if count != cell['fresh_count']:
            raise ValueError('Fresh cell has an unexpected row count')
        receipts.append(receipt)
        sources.append(dict(path=receipt['path'], identity=receipt['identity'], native=cell['task'] == 'mqar'))
    segments = segment_order(plan['cells'], plan['mode'])
    if plan['mode'] == 'original-prefix':
        original = plan['original_joint']
        sources.insert(0, dict(path=original['path'], identity=original['identity'], native=False))
        segments = [[(0, i) for i in range(99840)]] + [[(s+1, i) for s, i in segment] for segment in segments]
    mixed = root/'joint-s100'; write_mixture(sources, mixed, segments, plan['tokenizer'], mode=plan['mode'])
    corpus = ExampleCorpus(mixed, verify=True)
    readouts = readout_counts((row['task'] for row in records(corpus)), plan['recipe']['data']['ruler']['tasks'])
    manifest = dict(id=RECIPE_ID, mode=plan['mode'], seed=100, train=str(mixed.resolve()), train_identity=corpus.identity,
        recipe_sha256=plan['recipe_sha256'], data_plan_sha256=file_hash(plan_path),
        parent_joint_identity=plan['parent_joint_identity'],
        examples=399360, fresh_examples=plan['fresh_examples'], original_examples=plan['original_examples'],
        tokenizer=plan['tokenizer'], cells=receipts, evaluations=plan['evaluations'], readout_counts=readouts,
        source_hashes={p['path']: p['sha256'] for p in plan['input_files']}, original_data_manifest=plan['original_data_manifest'],
        original_corpora=plan['original_cells'], duplicate_audit=guard.report(), original_qa_audit=prior_report,
        audit=dict(exact_total_budget=True, equal_family_and_ruler_task_counts=True, balanced_readouts=True,
            fresh_prompt_and_encoded_uniqueness=True, fresh_synthetic_case_uniqueness=True,
            no_heldout_qa_questions=True, qa_training_source_only=True, original_qa_document_scope_preserved=True,
            unchanged_evaluations=True, no_truncation=True, native_mqar_identity_mapping=True,
            original_prefix_contract_satisfied=True))
    atomic_json(root/'data_manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    plan = sub.add_parser('plan')
    plan.add_argument('--mode', choices=MODES, required=True)
    for name in ('recipe', 'original-data-manifest', 'assets', 'ruler', 'stories', 'tokenizer-path', 'output'):
        plan.add_argument('--'+name, type=Path, required=True)
    generation = sub.add_parser('generate'); generation.add_argument('--plan', type=Path, required=True)
    generation.add_argument('--cell-index', type=int, required=True)
    join = sub.add_parser('assemble'); join.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    result = freeze_plan(args) if args.command == 'plan' else generate_cell(args.plan, args.cell_index) if args.command == 'generate' else assemble(args.plan)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
