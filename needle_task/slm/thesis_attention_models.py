"""Historical Transformer weights with explicit full/SWA training and TOVA eval."""
from dataclasses import asdict
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..model import build_model
from ..transformer import rotate_half
from .thesis_streaming import StreamingTransformer


class AttentionBaseline(nn.Module):
    def __init__(self, *, policy, capacity, window, sinks, tie_break, **kwargs):
        super().__init__()
        self.reader = build_model(**kwargs)
        self.cfg = self.reader.cfg
        self.policy,self.capacity,self.window,self.sinks = policy,capacity,window,sinks
        self.tie_break = tie_break
        # Validate policy geometry with the same deployed adapter used for evaluation.
        self.adapter()

    def adapter(self):
        return StreamingTransformer(self.reader,policy=self.policy,capacity=self.capacity,
            window=self.window,sinks=self.sinks,tie_break=self.tie_break,prefill_convention='streaming')

    def get_extra_state(self):
        return dict(reader=asdict(self.cfg),policy=self.policy,capacity=self.capacity,
                    window=self.window,sinks=self.sinks,tie_break=self.tie_break,
                    prefill_convention='streaming',tova_training='full_attention')

    def set_extra_state(self,state):
        if state != self.get_extra_state():
            raise RuntimeError('Attention baseline configuration differs from checkpoint')

    def _window_block(self, block, x, valid):
        attn = block.attn
        b,t,d = x.shape
        q,k,v = attn.qkv(block.attn_norm(x)).view(b,t,3,attn.n_heads,attn.head_dim).unbind(2)
        q,k,v = (a.transpose(1,2) for a in (q,k,v))
        cos,sin = attn.rope(t,x.device,q.dtype)
        q,k = q*cos+rotate_half(q)*sin,k*cos+rotate_half(k)*sin
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=valid,
            dropout_p=attn.drop.p if self.training else 0.,
            scale=attn.attention_multiplier/math.sqrt(attn.head_dim))
        x = x+attn.out(y.transpose(1,2).reshape(b,t,d))
        return x+block.ffn(block.ffn_norm(x))

    def forward(self,input_ids,grad_checkpoint=False):
        if self.policy == 'tova' and not self.training:
            adapter = self.adapter()
            return adapter.prefill(input_ids,adapter.new_cache(),return_all_logits=True)
        if self.policy != 'swa_sinks':
            return self.reader(input_ids,grad_checkpoint=grad_checkpoint)
        t = input_ids.shape[1]
        if t > self.cfg.max_seq_len:
            raise ValueError('Sequence exceeds configured maximum length')
        positions = torch.arange(t,device=input_ids.device)
        q,k = positions[:,None],positions[None,:]
        valid = (k<=q)&((k<self.sinks)|(k>=q-self.window+1))
        x = self.reader.drop(self.reader.tok_emb(input_ids))
        for block in self.reader.blocks:
            if grad_checkpoint and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(self._window_block,block,x,valid,use_reentrant=False)
            else:
                x = self._window_block(block,x,valid)
        return F.linear(self.reader.norm(x),self.reader.tok_emb.weight)
