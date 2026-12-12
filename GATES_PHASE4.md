# Gates: Phase 4 — Multi-head attention and masks

Scope: Implement parallel multi-head attention with learnable projections, reusable padding/causal masks, PyTorch-reference equivalence, mask analysis artifacts, and comprehensive tests.

- [x] G1: `MultiHeadAttention` maps `[B, T, d_model]` inputs to `[B, T, d_model]` outputs.
  CHECK: python -c "import torch; from src.attention.multi_head import MultiHeadAttention; model=MultiHeadAttention(d_model=16,num_heads=4); output=model(torch.randn(3,5,16)); assert output.shape==(3,5,16),output.shape; print('multihead-shape-ok')"
  EXPECT: multihead-shape-ok
  EVIDENCE: multihead-shape-ok

- [x] G2: The model rejects dimensions that cannot be divided evenly among heads.
  CHECK: python -m pytest -q tests/test_attention.py -k rejects_non_divisible
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .                                                                        [100%] | 1 passed, 27 deselected in 0.94s

- [x] G3: Heads are computed in parallel through reshape/permute and one batched attention operation rather than a Python head loop.
  CHECK: python -c "import inspect; from src.attention.multi_head import MultiHeadAttention; source=inspect.getsource(MultiHeadAttention.forward); assert 'transpose(1, 2)' in source; assert 'for head' not in source; print('parallel-heads-ok')"
  EXPECT: parallel-heads-ok
  EVIDENCE: parallel-heads-ok

- [x] G4: Padding-mask helpers create valid-token masks and the conventional PyTorch key-padding inverse.
  CHECK: python -c "import torch; from src.attention.masks import create_padding_mask,create_key_padding_mask,expand_padding_mask; valid=create_padding_mask([4,2],5); ignored=create_key_padding_mask([4,2],5); expanded=expand_padding_mask(valid); assert valid.shape==(2,5) and expanded.shape==(2,1,1,5); assert valid[0].tolist()==[True,True,True,True,False]; assert torch.equal(ignored,~valid); print('padding-mask-helper-ok')"
  EXPECT: padding-mask-helper-ok
  EVIDENCE: padding-mask-helper-ok

- [x] G5: The causal mask allows only current and past positions.
  CHECK: python -c "import torch; from src.attention.masks import create_causal_mask; mask=create_causal_mask(4); expected=torch.tril(torch.ones(4,4,dtype=torch.bool)); assert torch.equal(mask,expected); assert mask[0].tolist()==[True,False,False,False]; print('causal-mask-helper-ok')"
  EXPECT: causal-mask-helper-ok
  EVIDENCE: causal-mask-helper-ok

- [x] G6: Combining padding and causal masks performs a broadcast logical AND.
  CHECK: python -c "import torch; from src.attention.masks import combine_masks,create_padding_mask,create_causal_mask,expand_padding_mask; padding=expand_padding_mask(create_padding_mask([4],5)); causal=create_causal_mask(5).view(1,1,5,5); combined=combine_masks(padding,causal); assert combined.shape==(1,1,5,5); assert torch.equal(combined,padding&causal); assert not combined[0,0,0,1]; print('combined-mask-ok')"
  EXPECT: combined-mask-ok
  EVIDENCE: combined-mask-ok

- [x] G7: Custom multi-head output and attention weights match `torch.nn.MultiheadAttention` without masks after copying weights.
  CHECK: python -m pytest -q tests/test_attention.py -k matches_pytorch_reference_without_mask
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: ..                                                                       [100%] | 2 passed, 26 deselected in 1.28s

- [x] G8: Custom multi-head output and attention weights match `torch.nn.MultiheadAttention` with padding and causal masks after copying weights.
  CHECK: python -m pytest -q tests/test_attention.py -k matches_pytorch_reference_with_mask
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: ....                                                                     [100%] | 4 passed, 24 deselected in 1.24s

- [x] G9: Padding-masked columns and causal-masked future positions receive exactly zero attention weight.
  CHECK: python -m pytest -q tests/test_attention.py -k masked_positions
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: ..                                                                       [100%] | 2 passed, 26 deselected in 1.20s

- [x] G10: The module returns per-head weights with shape `[B, H, T_q, T_k]` and exposes its parameter count.
  CHECK: python -c "import torch; from src.attention.multi_head import MultiHeadAttention; from src.gan.utils import count_parameters; model=MultiHeadAttention(16,4); output,weights=model(torch.randn(2,5,16),return_attention_weights=True); assert weights.shape==(2,4,5,5); assert count_parameters(model)==4*16*16+4*16; print('multihead-weights-count-ok')"
  EXPECT: multihead-weights-count-ok
  EVIDENCE: multihead-weights-count-ok

- [x] G11: A report-ready heatmap demonstrates unmasked, padding-masked, and causal-masked attention matrices.
  CHECK: python -c "from pathlib import Path; path=Path('report/figures/attention_masks.png'); assert path.is_file() and path.stat().st_size>10000; print('attention-heatmap-ok',path.stat().st_size)"
  EXPECT: attention-heatmap-ok
  EVIDENCE: attention-heatmap-ok 73031

- [x] G12: The complete automated test suite and multi-head documentation checks pass.
  CHECK: python -m pytest -q
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .................................................................        [100%] | 65 passed in 5.70s
