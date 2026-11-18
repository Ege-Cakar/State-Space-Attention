"""Fresh N256 tasks; balanced hop counts, native generator, disjoint source strings."""
import random
from needle_task.config import DataConfig
from needle_task.data import _generate_khop
from needle_task.slm.posttrain_data import text_example

HOPS=(4,8,16)


def generate_rows(count,seed,excluded):
    rng=random.Random(seed)
    for i in range(count):
        cfg=DataConfig(task='khop',context_length=256,payload_vocab_size=4,khop_k=HOPS[i%3])
        while True:
            example=_generate_khop(cfg,rng)
            if example.context not in excluded:break
        excluded.add(example.context)
        yield text_example(example,'khop',i)
