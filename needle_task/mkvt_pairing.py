"""Two separate queries per original character-MKVT context; no placement changes."""
import random
import re
from .data import NeedleDataset, SPLICE_GAP, collate_examples


class PairedQueryDataset(NeedleDataset):
    def __init__(self, cfg, split, tokenizer):
        if (split != 'train' or cfg.task != 'lm_vt' or cfg.mkvt_tokenization != 'legacy'
                or cfg.chain_length != 1 or cfg.alias_query != 'name' or cfg.query_predictability != 1):
            raise ValueError('Paired queries require original character MKVT training with eligible name queries')
        super().__init__(cfg, split, tokenizer)
        if self.size % 2:
            raise ValueError('Paired queries need an even number of answer presentations')
        self.pattern = re.compile(r'VAR ([a-z]{%d}) = ([0-9]{%d}) \. ' % (cfg.key_length, cfg.value_length))

    def __getitem__(self, idx):
        import torch
        item = super().__getitem__(idx // 2)
        end = item['answer_start'] - self.cfg.key_length - 2
        context = item['sequence'][:end]
        query = item['sequence'][end + 1:item['answer_start'] - 1]
        bindings = list(self.pattern.finditer(context))
        doc_length = len(context) - sum(m.end() - m.start() for m in bindings)
        injected, alternatives = 0, []
        for m in bindings:
            if (m[1].startswith(self.cfg.trigger_token) and m[1] != query
                    and doc_length - (m.start() - injected) > SPLICE_GAP):
                alternatives.append(m)
            injected += m.end() - m.start()
        item['paired_different'] = bool(alternatives)
        if idx % 2 and alternatives:
            m = random.Random((self.seed + idx // 2) ^ 0x51A7).choice(alternatives)
            sequence = context + '?' + m[1] + '=' + m[2] + '$'
            item.update(sequence=sequence, answer=m[2],
                        input_ids=torch.tensor(self.tokenizer.encode(sequence), dtype=torch.long),
                        needle_spans=((m.start(), m.end() - m.start()),),
                        answer_spans=((m.start(2), len(m[2])),))
        return item


class PairBatchSampler:
    def __init__(self, size, batch_size, generator):
        if size % 2 or batch_size < 2 or batch_size % 2:
            raise ValueError('Paired queries need an even dataset and even batch size >= 2')
        self.size, self.batch_size, self.generator = size, batch_size, generator

    def __len__(self):
        return (self.size + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        import torch
        order = torch.randperm(self.size // 2, generator=self.generator).tolist()
        for start in range(0, len(order), self.batch_size // 2):
            yield [i for group in order[start:start + self.batch_size // 2] for i in (2 * group, 2 * group + 1)]


def collate_pairs(items, pad_id):
    batch = collate_examples(items, pad_id)
    batch['paired_different_count'] = sum(item['paired_different'] for item in items)
    return batch
