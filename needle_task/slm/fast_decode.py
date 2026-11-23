"""Deployable-speed inference for the native LocalLM SSA and Transformer.

The same read as cached_decode.CachedDecoder (SSA) and kv_cache's decoder (Transformer), restructured so that a
decode step has fixed shapes and replays as one CUDA graph. No existing module or model weight is changed.
  K/V slots  SSA keeps mem_chunks + window_chunks + 1 chunk slots per layer. Keys are stored already rotated to
             their original positions; a dropped chunk's slot receives the next chunk, so cached K/V never moves.
             The Transformer keeps one buffer of max_len positions and reads only the 128-key blocks written.
  bf16_copy  on bf16 checkpoints, one bf16 copy of every nn.Linear weight, of the LM head and of the SSA slot
             embedding: the values autocast produces at every call, cast once.
  eviction   the scorer runs with the native sweep's shapes on raw token embeddings, eagerly or replayed from a
             CUDA graph of those same kernels, and is never compiled.
  prefill    SSA: the scorer sweep, one decision per graph replay, on raw token ids, and a last-position LM head.
             block=0: then ONE native parallel read, K/V kept for the final residents only. Skipped relative to
             the native forward, all value-dead at inference: the batched re-scoring, the straight-through weights
             (exactly 1) and the second attention call that carries their gradient. block=n: the prompt is read n
             chunk steps at a time against the slots (SDPA), so prompt state is slots + one block at any length,
             and the scorer runs ahead on a second CUDA stream. Transformer: the native dense read.
  compiled   layer pieces through torch.compile (changes the reader's floating-point rounding).
  flex       attention through FlexAttention (its split-KV decoding kernel on CUDA), over explicit key blocks.
  graph      the step, the admission and the sweep decision each captured once as a CUDA graph.
graph, compiled and flex default to on for CUDA models. With all three off the same functions run eagerly with
SDPA attention: the reference that tests pin against the native forward. Validate tokens on the actual
checkpoint, device and precision before quoting scores from the fast path.
"""
import copy
from contextlib import nullcontext

import torch
from torch.nn import functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from .models import LocalLM
from ..ssa import apply_rope, rope_tables
from ..ssa_parallel import Membership, forward_parallel, n_chunks, standardize_scores
from ..transformer import rotate_half

BLOCK = 128          # sparse key block of the Transformer buffer: a step reads the blocks written so far
TILE = 32            # sparse key block of the SSA slots, whose count is padded to a multiple of it


def _blocks(used, count, size, length):
    """FlexAttention block mask of one query over `count` key blocks of `size`, the first `used` [1, 1, 1] read.
    Its decoding kernel spreads keys over thread blocks only when it is given one."""
    return BlockMask.from_kv_blocks(used, torch.arange(count, dtype=torch.int32, device=used.device).view(1, 1, 1, -1),
                                    BLOCK_SIZE=size, seq_lengths=(1, length))
_COMPILED = {}


def _compiled(fn):
    if fn not in _COMPILED:
        _COMPILED[fn] = torch.compile(fn, fullgraph=True, dynamic=False)
    return _COMPILED[fn]


def bf16_linears(module):
    """`module` with every nn.Linear weight replaced by a bf16 copy; every other parameter is shared."""
    clone = copy.deepcopy(module, {id(p): p for p in module.parameters()})
    for m in clone.modules():
        if isinstance(m, torch.nn.Linear):
            m.weight = torch.nn.Parameter(m.weight.detach().to(torch.bfloat16), requires_grad=False)
    return clone


def _ssa_pre(blk, x, cos, sin, seg):
    """Per token: the roped query, the roped key stacked with the value (storage dtype), and the slot logit biases."""
    a = blk.attn
    q, k, v = a.qkv(blk.n1(x)).view(*x.shape[:2], 3, a.h, a.dh).permute(2, 0, 3, 1, 4)
    k, v = a.storage(k, v)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    return q, torch.stack([k.to(v.dtype), v]), None if seg is None else torch.einsum('bhld,mhd->bhlm', q, seg) / a.dh ** .5


def _ssa_post(blk, x, o):
    x = x + blk.attn.out(o.transpose(1, 2).reshape(x.shape))
    return x + blk.ffn(blk.n2(x))


def _tf_rope(attn, positions, dtype):
    emb = torch.outer(positions.float(), attn.rope.inv_freq).repeat(1, 2)[None, None]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _tf_pre(blk, x, cos, sin):
    a = blk.attn
    q, k, v = (t.transpose(1, 2) for t in
               a.qkv(blk.attn_norm(x)).view(*x.shape[:2], 3, a.n_heads, a.head_dim).unbind(2))
    return q * cos + rotate_half(q) * sin, torch.stack([k * cos + rotate_half(k) * sin, v]), None


def _tf_post(blk, x, o):
    x = x + blk.attn.out(o.transpose(1, 2).reshape(x.shape))
    return x + blk.ffn(blk.ffn_norm(x))


def _logits(norm, x, head):
    return F.linear(norm(x), head)[:, -1]


def _sdpa(q, keys, values, qseg, valid, logical, scale, block_mask=None):
    """Reference attention. valid [B, queries, keys] marks the keys a query reads; logical gives a key's memory
    slot for that query (-1 off memory), whose slot bias is added to the logit."""
    bias = q.new_zeros(valid.shape, dtype=torch.float32)[:, None]
    if qseg is not None:
        index = logical[:, None].clamp(min=0).expand(-1, qseg.shape[1], -1, -1)
        bias = torch.where(logical[:, None] >= 0, qseg.gather(3, index).float(), bias)
    return F.scaled_dot_product_attention(q, keys, values, scale=scale,
                                          attn_mask=bias.masked_fill(~valid[:, None], float('-inf')))


def _flex(attend):
    def run(q, keys, values, qseg, valid, logical, scale, block_mask=None):
        def score_mod(score, b, h, qi, ki):
            if qseg is not None:
                slot = logical[b, qi, ki]
                score = torch.where(slot >= 0, score + qseg[b, h, qi, slot.clamp(min=0)], score)
            return torch.where(valid[b, qi, ki], score, -float('inf'))
        return attend(q.to(keys.dtype), keys, values, score_mod=score_mod, block_mask=block_mask, scale=scale)
    return run


class _Decoder:
    """Precision, weight copies, fast-path switches and graph capture shared by both decoders."""

    def _setup(self, model, architecture, batch, graph, bf16_copy, compiled, flex):
        if type(model) is not LocalLM or model.architecture != architecture:
            raise ValueError(f'{type(self).__name__} needs a native LocalLM {architecture}')
        precision = getattr(model, 'evaluation_precision', 'float32')
        if precision not in ('float32', 'bfloat16'):
            raise ValueError('Unsupported evaluation precision')
        self.model, self.B, self.device = model, batch, next(model.parameters()).device
        cuda = self.device.type == 'cuda'
        self.bf16 = precision == 'bfloat16'
        if self.bf16 and not cuda:
            raise ValueError('bfloat16 evaluation requires CUDA')
        self.graph, self.compiled = (cuda if flag is None else flag for flag in (graph, compiled))
        self.flex = cuda if flex is None else flex
        if (self.graph or self.compiled) and not cuda:
            raise ValueError('graph and compiled need a CUDA model')
        self._modes()
        copies = self.bf16 and (bf16_copy is None or bf16_copy)
        self.dtype = torch.bfloat16 if self.bf16 else torch.float32
        self.reader = bf16_linears(model.reader) if copies else model.reader
        table = self.reader.tok if architecture == 'ssa' else self.reader.tok_emb
        self.head = table.weight.detach().to(torch.bfloat16) if copies else table.weight
        self._attend = _flex(_compiled(flex_attention) if cuda else flex_attention) if self.flex else _sdpa
        self._head = _compiled(_logits) if self.compiled else _logits
        self.n = 0                                             # tokens consumed; 0 until prefill
        return copies

    def _modes(self):
        if any(m.training for m in self.model.modules()):
            raise ValueError('fast decoding requires model.eval()')

    def _context(self):
        if torch.is_grad_enabled():
            raise ValueError('fast decoding requires torch.no_grad()')
        # No cast cache: a graph captured after a warm-up would otherwise read autocast's cached weight casts,
        # which are freed when the context exits.
        return torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False) if self.bf16 else nullcontext()

    def _capture(self, *names, streams={}):
        """One CUDA graph per state update, each after three eager runs on a side stream (compilation, cuBLAS
        and allocator warm-up). The state they run on is a placeholder; prefill overwrites all of it. A graph
        that will replay concurrently with another is captured on its own stream (`streams`): cuBLAS kernels
        bake in the capture stream's workspace, which two graphs captured on one stream would share."""
        self._graphs = {}
        with torch.no_grad(), self._context():
            for name in names:
                fn, side = getattr(self, '_' + name), torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(3):
                        fn()
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=streams.get(name)):
                    out = fn()
                self._graphs[name] = graph, out

    def _run(self, name):
        if self.graph:
            graph, out = self._graphs[name]
            graph.replay()
            return out
        with self._context():
            return getattr(self, '_' + name)()

    def step(self, token):
        if not self.n or token.shape != (self.B, 1):
            raise ValueError('step requires prefill followed by one token per row')
        self._room()
        self.token.copy_(token)
        logits = self._run('step').clone()
        self.n += 1
        self._advance()
        return logits


class FastSSADecoder(_Decoder):
    """prefill(ids), then step(token); each returns next-token logits [B, V]. Caller owns eval mode and no_grad.

    `batch` rows of equal unpadded length. Prompts hold at most `max_prompt` tokens (default cfg.max_seq_len: the
    buffers of prompt token ids and per-step residents); generation length is unbounded. `block` = 0 reads the
    prompt with one native parallel pass; `block` = n > 0 reads it n chunk steps at a time against the slots.
    Bookkeeping follows ssa_parallel.replay: `order` lists resident chunk ids in logical slot order, which indexes
    the reader's slot bias; `residents[:, k]` is the order chunk step k reads.
    """

    def __init__(self, model, *, batch=1, max_prompt=None, block=0, graph=None, bf16_copy=None, compiled=None, flex=None):
        copies = self._setup(model, 'ssa', batch, graph, bf16_copy, compiled, flex)
        c = self.cfg = model.reader.cfg
        if (c.position_mode != 'original' or c.evict_mode != 'learned' or c.evict_delay or c.score_ema
                or c.mem_chunks < 1):
            raise ValueError('Fast decoding requires original-position plain learned SSA')
        if block and block < max(c.window_chunks, 1):
            raise ValueError('A prompt block must span at least the window')
        self.scorer = bf16_linears(model.scorer) if copies else model.scorer
        seg = self.reader.seg.view(c.mem_chunks, c.n_heads, -1) if c.seg_bias else None
        self.seg = seg.detach().to(torch.bfloat16) if copies and c.seg_bias else seg
        B, C, M, w, n, dev = batch, c.chunk_size, c.mem_chunks, c.window_chunks, block, self.device
        P = self.P = M + w + 1                                 # chunk slots: memory, window, current chunk
        S = self.S = -(-P * C // TILE) * TILE                  # token slots per layer; the padding is never valid
        self.Dh, self.block = c.d_model // c.n_heads, block
        self.T = max(n_chunks(max_prompt or c.max_seq_len, C), P + 4)     # chunk steps a prompt may hold
        full = lambda *shape, fill=-1: torch.full(shape, fill, dtype=torch.long, device=dev)
        arange = lambda count: torch.arange(count, device=dev)
        self.kv = torch.zeros(c.n_layers, 2, B, c.n_heads, S, self.Dh, dtype=self.dtype, device=dev)
        self.slot_ids = full(B, P, C, fill=c.pad_id)           # token ids per chunk slot (the scorer's input)
        self.slot_chunk = full(B, P)                           # chunk id per chunk slot after a prefill, -1 free
        self.order, self.l2p = full(B, M), full(B, M)          # resident chunk id / chunk slot per logical slot
        self.win_p, self.cur_p = full(B, w), full(B, fill=0)   # chunk slots of the window (oldest first), current
        self.logical = full(B, P + 1)                          # logical slot per chunk slot, -1 off memory;
        self.valid = torch.zeros(B, P + 1, dtype=torch.bool, device=dev)   # column P: absent chunks and padding
        self.length, self.k, self.token = full(1, fill=0), full(1, fill=0), full(B, 1, fill=c.pad_id)
        self.t0, self.e, self.part = full(1, fill=0), full(1, fill=0), full(1)   # block start, end row, partial chunk
        self.ids = full(B, self.T + n, C, fill=c.pad_id)       # prompt token ids by chunk
        self.residents = full(B, self.T + n + 1, M)
        self.tok_chunk, self.tok_off = (arange(S) // C).clamp(max=P), arange(S) % C
        self.rows, self.offsets, self.block_range = arange(B)[:, None], arange(C), arange(n)
        self.slots_m, self.win_range = arange(M).expand(B, M), arange(w)
        self.causal = arange((P + n) * C)[None] % C <= arange(n * C)[:, None] % C   # key offset <= query offset
        self.blocks = _blocks(torch.full((1, 1, 1), S // TILE, dtype=torch.int32, device=dev), S // TILE, TILE, S) if self.flex else None
        self._pre, self._post = (_compiled(f) if self.compiled else f for f in (_ssa_pre, _ssa_post))
        if self.graph:
            self.side = torch.cuda.Stream()                    # the scorer's stream during a blocked prefill
            self.order.copy_(self.slots_m)                     # placeholder: a full memory after P chunks
            self.slot_chunk.copy_(torch.cat([arange(M), P - w + arange(w), full(1)]))
            self._adopt(P * C)
            self.k.fill_(w + M)
            self.t0.fill_(P)
            self.e.fill_(P + n)
            self._capture('step', 'evict', 'sweep_step', *(['block'] if block else []), streams={'sweep_step': self.side})
            self.n = 0

    def _tables(self):
        park = lambda p: torch.where(p >= 0, p, self.P)
        self.logical.fill_(-1).scatter_(1, park(self.l2p), self.slots_m)
        self.valid.copy_(self.logical >= 0)
        self.valid.scatter_(1, torch.cat([park(self.win_p), self.cur_p[:, None]], 1), True)
        self.logical[:, self.P], self.valid[:, self.P] = -1, False

    def _adopt(self, length):
        """Decode state after reading `length` tokens, from the chunk each slot holds and the final residents."""
        c = self.cfg
        cur, w = length // c.chunk_size, c.window_chunks

        def find(chunks):                                      # chunk ids [B, n] -> their chunk slot, -1 if absent
            hit = (self.slot_chunk[:, None] == chunks[:, :, None]) & (chunks >= 0)[:, :, None]
            return torch.where(hit.any(2), hit.int().argmax(2), -1)
        here = find(self.order.new_full((self.B, 1), cur))[:, 0]
        self.l2p.copy_(find(self.order))
        self.win_p.copy_(find((cur - w + self.win_range).expand(self.B, -1)))
        self.cur_p.copy_(torch.where(here >= 0, here, (self.slot_chunk < 0).int().argmax(1)))   # else the first free slot
        self.length.fill_(length)
        self.n, self.n_mem = length, min(c.mem_chunks, max(0, cur - w))
        self._tables()

    def _decide(self, residents, candidate, window, full_ids):
        """ssa_parallel.sweep_decisions' scorer call and argmin: the slate index to drop."""
        kw = {'slate_pos': full_ids.float() / 1024.0} if self.scorer.posf is not None else {}
        scores = self.scorer(residents, candidate, window, **kw)
        return (standardize_scores(scores) if self.cfg.score_norm else scores).argmin(1)

    def _keep(self, drop):
        return self.slots_m + (self.slots_m >= drop[:, None]).long()

    def _sweep_start(self, ids):
        """Keeps the prompt's token ids for the scorer and writes the residents of the chunk steps that precede the
        first scorer call (memory still filling). Returns that step."""
        c, (B, L) = self.cfg, ids.shape
        first = min(L // c.chunk_size, c.window_chunks + c.mem_chunks)
        self.ids.fill_(c.pad_id)
        self.ids.view(B, -1)[:, :L] = ids
        filled = (torch.arange(first + 1, device=ids.device) - c.window_chunks).clamp(0, c.mem_chunks)[:, None]
        self.residents[:, :first + 1] = torch.where(self.slots_m[0] < filled, self.slots_m[0], -1)
        self.order.copy_(self.residents[:, first])
        self.k.fill_(first)
        return first

    def _sweep_step(self):
        """ssa_parallel.replay's chunk step self.k with a full memory: decide, then record what step k + 1 reads."""
        w, k, ids, embed = self.cfg.window_chunks, self.k, self.ids, self.reader.tok
        full = torch.cat([self.order, (k - w).expand(self.B, 1)], 1)
        drop = self._decide(embed(ids[self.rows, self.order]), embed(ids.index_select(1, k - w)),
                            embed(ids.index_select(1, k - w + 1 + self.win_range)), full)
        self.order.copy_(full.gather(1, self._keep(drop)))
        k.add_(1)
        self.residents.index_copy_(1, k, self.order[:, None])

    def prefill(self, ids):
        C = self.cfg.chunk_size
        if ids.ndim != 2 or ids.shape[0] != self.B or not 1 <= ids.shape[1] <= self.T * C:
            raise ValueError(f'prefill requires {self.B} rows of 1 to {self.T * C} tokens')
        self._modes()
        with self._context():
            first = self._sweep_start(ids)
            logits = (self._read_blocks if self.block else self._read_native)(ids, first)
            self._adopt(ids.shape[1])
            return logits

    def _read_native(self, ids, first):
        """The scorer sweep, then ONE native parallel read of the prompt; K/V is kept for the final residents only."""
        c, B, P, S, Dh, (_, L) = self.cfg, self.B, self.P, self.S, self.Dh, ids.shape
        C, M, w, H = c.chunk_size, c.mem_chunks, c.window_chunks, c.n_heads
        T, cur = n_chunks(L, C), L // C
        for _ in range(first, cur):
            self._run('sweep_step')
        valid = self.slots_m[0] < (torch.arange(T, device=ids.device) - w).clamp(0, M)[:, None]
        mem = Membership(self.residents[:, :T], valid, ids.new_zeros(B, 0, M + 1), ids.new_zeros(B, 0, M),
                         ids.new_zeros(B, 0))
        chunks = torch.cat([self.order, (cur - w + torch.arange(w + 1, device=ids.device)).expand(B, -1)], 1).clamp(min=-1)
        if L % C == 0:
            chunks[:, -1] = -1                                 # the current chunk holds nothing yet
        self.slot_chunk.copy_(chunks)                          # logical slot m in chunk slot m, window, current
        pos = (chunks.clamp(min=0)[:, :, None] * C + self.offsets).flatten(1).clamp(max=L - 1)
        self.slot_ids.copy_(ids.gather(1, pos).view(B, P, C))
        pos = F.pad(pos, (0, S - P * C))                       # absent chunks read position 0 and stay invalid
        cos, sin = rope_tables(pos, Dh, c.rope_theta, self.reader.tok.weight.dtype)
        index = pos[:, :, None, None, None].expand(B, S, 2, H, Dh)

        def keep(i, attn):
            def hook(module, inputs, output):
                k, v = attn.storage(*output.view(B, -1, 3, H, Dh)[:, :, 1:].gather(1, index).permute(2, 0, 3, 1, 4))
                self.kv[i, 0], self.kv[i, 1] = apply_rope(k, cos[:, None], sin[:, None]), v
            return hook
        handles = [blk.attn.qkv.register_forward_hook(keep(i, blk.attn)) for i, blk in enumerate(self.reader.blocks)]
        try:
            _, h = forward_parallel(self.reader, ids, mem, need_logits=False, return_h=True)
        finally:
            for handle in handles:
                handle.remove()
        return _logits(self.reader.norm, h.flatten(1, 2)[:, L - 1:L], self.head)

    def _read_blocks(self, ids, first):
        """The prompt `block` chunk steps at a time, each block through every layer against the slots: state stays
        slots + one block. With graphs the scorer runs one block ahead on a second CUDA stream."""
        c, n, L = self.cfg, self.block, ids.shape[1]
        C, T, done = c.chunk_size, n_chunks(L, c.chunk_size), L // c.chunk_size
        ends = [min(t0 + n, done) for t0 in range(0, T, n)]    # the residents row each block ends on
        main, swept, ready = torch.cuda.current_stream() if self.graph else None, first, {}

        def sweep(j):                                          # the decisions block j needs, then a marker
            nonlocal swept
            with torch.cuda.stream(self.side) if self.graph else nullcontext():
                for _ in range(swept, ends[j]):
                    self._run('sweep_step')
                swept = max(swept, ends[j])
                if self.graph:
                    ready[j] = torch.cuda.Event()
                    ready[j].record()
        self.slot_chunk.fill_(-1)
        if self.graph:
            self.side.wait_stream(main)
        sweep(0)
        for j, t0 in enumerate(range(0, T, n)):
            if j + 1 < len(ends):
                sweep(j + 1)
            if self.graph:
                main.wait_event(ready[j])
            self.t0.fill_(t0)
            self.e.fill_(ends[j])
            self.part.fill_(done if t0 + n >= T and L % C else -1)
            x = self._run('block')
        if self.graph:
            main.wait_stream(self.side)
        return _logits(self.reader.norm, x[:, L - 1 - t0 * C:L - t0 * C], self.head)

    def _block(self):
        """Chunk steps t0 .. t0 + block - 1 through every layer. A query reads its residents and window from the
        slots or from this block. Then the chunks to hold after the block (the residents of step `e`, its window,
        a partial current chunk) that no slot holds take the slots of chunks no longer needed."""
        c, r, B, n, P, Dh = self.cfg, self.reader, self.B, self.block, self.P, self.Dh
        C, w = c.chunk_size, c.window_chunks
        t = self.t0 + self.block_range                                    # this block's chunk steps [n]
        key = torch.cat([self.slot_chunk, t.expand(B, n)], 1)[:, None]    # chunk id of each key chunk [B, 1, P + n]
        step = t[None, :, None]
        hit = (self.residents.index_select(1, t)[..., None] == key[:, :, None]) & (key[:, :, None] >= 0)
        logical = torch.where(hit.any(2), hit.int().argmax(2), -1)        # logical slot of a key chunk at a step
        spread = lambda z: z.repeat_interleave(C, 1).repeat_interleave(C, 2)   # chunk pairs -> token pairs
        valid = spread((logical >= 0) | ((key >= 0) & (key >= step - w) & (key < step))) | (spread(key == step) & self.causal)
        logical = spread(logical) if c.seg_bias else None
        need = torch.cat([self.residents.index_select(1, self.e)[:, 0], (self.e - w + self.win_range).expand(B, -1),
                          self.part.expand(B, 1)], 1)                     # chunks to hold after the block [B, P]
        held = self.slot_chunk[:, :, None] == need[:, None]               # [B, slot, needed]
        kept, new = held.any(2) & (self.slot_chunk >= 0), (need >= 0) & ~held.any(1)
        pair = ~kept[:, :, None] & new[:, None] & ((~kept).cumsum(1)[:, :, None] == new.cumsum(1)[:, None])
        fresh = pair.any(2)                                               # slots that take a chunk of this block
        chunk = torch.where(fresh, need.gather(1, pair.int().argmax(2)), torch.where(kept, self.slot_chunk, -1))
        self.slot_ids.copy_(torch.where(fresh[:, :, None], self.ids[self.rows, chunk.clamp(min=0)], self.slot_ids))
        source = ((chunk - self.t0).clamp(0, n - 1)[:, :, None] * C + self.offsets).flatten(1)
        source = source[None, :, None, :, None].expand(2, B, c.n_heads, P * C, Dh)
        fresh = fresh.repeat_interleave(C, 1)[None, :, None, :, None]
        x = r.tok(self.ids.index_select(1, t).flatten(1))
        cos, sin = rope_tables((t[:, None] * C + self.offsets).flatten(), Dh, c.rope_theta, x.dtype)
        for i, blk in enumerate(r.blocks):
            q, kv, qseg = self._pre(blk, x, cos, sin, self.seg)
            slots = self.kv[i][:, :, :, :P * C]
            both = torch.cat([slots, kv], 3)
            x = self._post(blk, x, _sdpa(q, both[0], both[1], qseg, valid, logical, Dh ** -.5))
            slots.copy_(torch.where(fresh, kv.gather(3, source), slots))
        self.slot_chunk.copy_(chunk)
        return x

    def _step(self):
        c, r, B = self.cfg, self.reader, self.B
        off = self.length % c.chunk_size
        valid = (self.valid[:, self.tok_chunk] & ((self.tok_chunk != self.cur_p[:, None]) | (self.tok_off <= off)))[:, None]
        logical = self.logical[:, self.tok_chunk][:, None] if c.seg_bias else None
        at = self.cur_p[:, None] * c.chunk_size + off          # this token's slot [B, 1]
        self.slot_ids.view(B, -1).scatter_(1, at, self.token)
        x = r.tok(self.token)
        cos, sin = rope_tables(self.length, self.Dh, c.rope_theta, x.dtype)
        at = at[None, :, None, :, None].expand(2, B, c.n_heads, 1, self.Dh)
        for i, blk in enumerate(r.blocks):
            q, kv, qseg = self._pre(blk, x, cos, sin, self.seg)
            self.kv[i].scatter_(3, at, kv)
            x = self._post(blk, x, self._attend(q, self.kv[i, 0], self.kv[i, 1], qseg, valid, logical,
                                                self.Dh ** -.5, self.blocks))
        self.length.add_(1)
        return self._head(r.norm, x, self.head)

    def _evict(self):
        """After a completed chunk with a full memory: the scorer drops one of residents ++ the chunk leaving the window."""
        c, B, C = self.cfg, self.B, self.cfg.chunk_size
        current = self.cur_p[:, None]
        candidate = self.win_p[:, :1] if c.window_chunks else current
        window = torch.cat([self.win_p[:, 1:], current], 1) if c.window_chunks else self.win_p
        full = torch.cat([self.order, (self.length // C - 1 - c.window_chunks).expand(B, 1)], 1)
        slots = torch.cat([self.l2p, candidate], 1)
        embed = lambda p: self.reader.tok(self.slot_ids.gather(1, p[:, :, None].expand(-1, -1, C)))
        drop = self._decide(embed(self.l2p), embed(candidate), embed(window), full)
        keep = self._keep(drop)
        self.order.copy_(full.gather(1, keep))
        self.l2p.copy_(slots.gather(1, keep))
        self.win_p.copy_(window)
        self.cur_p.copy_(slots.gather(1, drop[:, None]).squeeze(1))   # the dropped chunk's slot takes the next chunk
        self._tables()

    def _room(self):
        pass

    def _advance(self):
        c = self.cfg
        k, w = self.n // c.chunk_size - 1, c.window_chunks
        if self.n % c.chunk_size:
            return
        if k >= w and self.n_mem == c.mem_chunks:
            return self._run('evict')
        current = self.cur_p[:, None]                          # memory still filling: nothing is dropped
        if k >= w:
            self.order[:, self.n_mem] = k - w
            self.l2p[:, self.n_mem:self.n_mem + 1] = self.win_p[:, :1] if w else current
            self.n_mem += 1
        if w:
            self.win_p.copy_(torch.cat([self.win_p[:, 1:], current], 1))
        used = torch.zeros_like(self.valid).scatter_(1, torch.cat([self.l2p, self.win_p], 1).clamp(min=-1) % (self.P + 1), True)
        self.cur_p.copy_((~used[:, :self.P]).int().argmax(1))  # first unused chunk slot
        self._tables()


class FastTransformerDecoder(_Decoder):
    """The same treatment for the standard full-attention LocalLM Transformer (kv_cache's decoder): prefill(ids),
    then step(token). One K/V buffer of `max_len` positions per layer (default cfg.max_seq_len, rounded up to a
    multiple of 128); a step reads only the 128-key blocks written so far."""

    def __init__(self, model, *, batch=1, max_len=None, graph=None, bf16_copy=None, compiled=None, flex=None):
        self._setup(model, 'transformer', batch, graph, bf16_copy, compiled, flex)
        c = self.cfg = model.reader.cfg
        if c.input_conv_width or c.attention_mode != 'standard' or c.attention_window:
            raise ValueError('Fast decoding requires a standard full-attention Transformer')
        a, dev = self.reader.blocks[0].attn, self.device
        self.limit = max_len or c.max_seq_len
        size = -(-self.limit // BLOCK) * BLOCK
        self.kv = torch.zeros(c.n_layers, 2, batch, a.n_heads, size, a.head_dim, dtype=self.dtype, device=dev)
        self.length = torch.zeros(1, dtype=torch.long, device=dev)
        self.token = torch.zeros(batch, 1, dtype=torch.long, device=dev)
        self.positions, self.scale = torch.arange(size, device=dev), c.attention_multiplier / a.head_dim ** .5
        self.used = torch.ones(1, 1, 1, dtype=torch.int32, device=dev)    # 128-key blocks written so far
        self.blocks = _blocks(self.used, size // BLOCK, BLOCK, size) if self.flex else None
        self._pre, self._post = (_compiled(f) if self.compiled else f for f in (_tf_pre, _tf_post))
        if self.graph:
            self._capture('step')

    def prefill(self, ids):
        if ids.ndim != 2 or ids.shape[0] != self.B or not 1 <= ids.shape[1] <= self.limit:
            raise ValueError(f'prefill requires {self.B} rows of 1 to {self.limit} tokens')
        self._modes()
        with self._context():
            r, L = self.reader, ids.shape[1]
            cos, sin = _tf_rope(r.blocks[0].attn, self.positions[:L], self.dtype)
            x = r.tok_emb(ids)
            for i, blk in enumerate(r.blocks):
                q, kv, _ = _tf_pre(blk, x, cos, sin)
                self.kv[i, :, :, :, :L] = kv
                x = _tf_post(blk, x, F.scaled_dot_product_attention(q, kv[0], kv[1], is_causal=True, scale=self.scale))
            self.length.fill_(L)
            self.n = L
            return _logits(r.norm, x[:, -1:], self.head)

    def _step(self):
        r, a, B = self.reader, self.reader.blocks[0].attn, self.B
        valid = (self.positions <= self.length).expand(B, 1, -1)
        self.used.copy_(self.length // BLOCK + 1)
        cos, sin = _tf_rope(a, self.length, self.dtype)
        at = self.length.view(1, 1, 1, 1, 1).expand(2, B, a.n_heads, 1, a.head_dim)
        x = r.tok_emb(self.token)
        for i, blk in enumerate(r.blocks):
            q, kv, _ = self._pre(blk, x, cos, sin)
            self.kv[i].scatter_(3, at, kv)
            x = self._post(blk, x, self._attend(q, self.kv[i, 0], self.kv[i, 1], None, valid, None, self.scale, self.blocks))
        self.length.add_(1)
        return self._head(r.norm, x, self.head)

    def _room(self):
        if self.n >= self.limit:
            raise ValueError('sequence exceeds the Transformer decoder max_len')

    def _advance(self):
        pass


def fast_greedy_generate(model, input_ids, *, max_new_tokens, device, decoder=None):
    """Greedy continuation from a fast decoder (built for this prompt's batch if none is passed)."""
    ids = torch.as_tensor(input_ids, dtype=torch.long, device=device)
    ids = ids[None] if ids.ndim == 1 else ids
    with torch.no_grad():
        if decoder is None:
            make = FastSSADecoder if model.architecture == 'ssa' else FastTransformerDecoder
            decoder = make(model, batch=ids.shape[0])
        logits = decoder.prefill(ids)
        for i in range(max_new_tokens):
            token = logits.argmax(-1, keepdim=True)
            ids = torch.cat([ids, token], 1)
            if i + 1 < max_new_tokens:
                logits = decoder.step(token)
    return ids
