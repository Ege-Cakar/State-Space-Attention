# laLTE, vendored

Upstream: https://github.com/idiap/hybrid-linear-sparse-attention at commit
`b786cbc625c0427a5becaa4ff11d9f73ecbf42eb` (MIT; see `LICENSES/MIT.txt` and `REUSE.toml`).

One change (our recorded commit `2bc36cd`): in training, `fla/layers/gated_deltanet.py` keeps the chunk
kernel for sequences of at most 64 tokens, which upstream routes to the fused-recurrent kernel and then
rejects. Evaluation, and training on longer sequences, are unchanged.

```diff
-        mode = 'fused_recurrent' if q_len <= 64 else self.mode
+        mode = self.mode if self.training else ('fused_recurrent' if q_len <= 64 else self.mode)
```
