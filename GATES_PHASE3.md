# Gates: Phase 3 — Scaled dot-product attention

Scope: Implement the scaled dot-product attention formula from scratch with arbitrary leading dimensions, boolean masking, explicit attention weights, validation, and PyTorch-reference tests.

- [x] G1: The attention package exposes a callable scaled dot-product attention implementation.
  CHECK: python -c "from src.attention.scaled_dot_product import scaled_dot_product_attention; assert callable(scaled_dot_product_attention); print('attention-api-ok')"
  EXPECT: attention-api-ok
  EVIDENCE: attention-api-ok

- [x] G2: The implementation computes `softmax(QK^T / sqrt(d_k))V` rather than delegating to a built-in attention layer.
  CHECK: python -c "import torch; from src.attention.scaled_dot_product import scaled_dot_product_attention; q=torch.tensor([[[1.0,2.0],[3.0,4.0]]]); k=torch.tensor([[[1.0,0.0],[0.0,1.0]]]); v=torch.tensor([[[1.0,2.0],[3.0,4.0]]]); out,weights=scaled_dot_product_attention(q,k,v); scores=q@k.transpose(-2,-1)/(q.size(-1)**0.5); expected_weights=scores.softmax(-1); expected=expected_weights@v; assert torch.allclose(weights,expected_weights); assert torch.allclose(out,expected); print('attention-formula-ok')"
  EXPECT: attention-formula-ok
  EVIDENCE: attention-formula-ok

- [x] G3: Batched and arbitrary-leading-dimension inputs produce correctly shaped outputs and weights.
  CHECK: python -c "import torch; from src.attention.scaled_dot_product import scaled_dot_product_attention; q=torch.randn(2,3,5,4); k=torch.randn(2,3,7,4); v=torch.randn(2,3,7,6); out,weights=scaled_dot_product_attention(q,k,v); assert out.shape==(2,3,5,6); assert weights.shape==(2,3,5,7); print('attention-leading-dims-ok')"
  EXPECT: attention-leading-dims-ok
  EVIDENCE: attention-leading-dims-ok

- [x] G4: Every unmasked attention row sums to one.
  CHECK: python -c "import torch; from src.attention.scaled_dot_product import scaled_dot_product_attention; _,weights=scaled_dot_product_attention(torch.randn(4,6,8),torch.randn(4,9,8),torch.randn(4,9,3)); assert torch.allclose(weights.sum(-1),torch.ones(4,6),atol=1e-6); print('attention-row-sums-ok')"
  EXPECT: attention-row-sums-ok
  EVIDENCE: attention-row-sums-ok

- [x] G5: Boolean masks follow the PyTorch convention: true positions are attended and false positions receive exactly zero weight.
  CHECK: python -c "import torch; from src.attention.scaled_dot_product import scaled_dot_product_attention; mask=torch.tensor([[True,True,False,False],[True,False,False,True],[False,True,True,True]]); _,weights=scaled_dot_product_attention(torch.randn(2,3,4),torch.randn(2,4,4),torch.randn(2,4,5),mask=mask); assert torch.count_nonzero(weights*(~mask))==0; assert torch.allclose(weights.sum(-1),torch.ones(2,3),atol=1e-6); print('attention-mask-ok')"
  EXPECT: attention-mask-ok
  EVIDENCE: attention-mask-ok

- [x] G6: Unmasked output matches `torch.nn.functional.scaled_dot_product_attention`.
  CHECK: python -c "import torch; import torch.nn.functional as F; from src.attention.scaled_dot_product import scaled_dot_product_attention; q=torch.randn(2,4,5,8); k=torch.randn(2,4,6,8); v=torch.randn(2,4,6,3); out,_=scaled_dot_product_attention(q,k,v); reference=F.scaled_dot_product_attention(q,k,v); torch.testing.assert_close(out,reference,rtol=1e-5,atol=1e-6); print('attention-reference-ok')"
  EXPECT: attention-reference-ok
  EVIDENCE: attention-reference-ok

- [x] G7: Masked output matches `torch.nn.functional.scaled_dot_product_attention`.
  CHECK: python -c "import torch; import torch.nn.functional as F; from src.attention.scaled_dot_product import scaled_dot_product_attention; q=torch.randn(2,4,5,8); k=torch.randn(2,4,6,8); v=torch.randn(2,4,6,3); mask=torch.rand(2,1,1,6)>0.3; out,_=scaled_dot_product_attention(q,k,v,mask=mask); reference=F.scaled_dot_product_attention(q,k,v,attn_mask=mask); torch.testing.assert_close(out,reference,rtol=1e-5,atol=1e-6); print('attention-masked-reference-ok')"
  EXPECT: attention-masked-reference-ok
  EVIDENCE: attention-masked-reference-ok

- [x] G8: Invalid query/key/value dimensions and non-boolean masks raise descriptive errors.
  CHECK: python -m pytest -q tests/test_attention.py -k invalid
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: ......                                                                   [100%] | 6 passed, 10 deselected in 1.97s

- [x] G9: A fully masked query row is rejected before softmax rather than silently producing NaNs.
  CHECK: python -m pytest -q tests/test_attention.py -k fully_masked
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .                                                                        [100%] | 1 passed, 13 deselected in 1.12s

- [x] G10: Gradients flow through the custom attention output to query, key, and value tensors.
  CHECK: python -m pytest -q tests/test_attention.py -k gradients
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .                                                                        [100%] | 1 passed, 13 deselected in 2.49s

- [x] G11: README documents the formula, boolean-mask semantics, and the `sqrt(d_k)` variance-stabilization rationale.
  CHECK: python -c "from pathlib import Path; text=Path('README.md').read_text(); required=['softmax(QK','sqrt(d_k)','true positions','variance']; missing=[item for item in required if item not in text]; assert not missing, missing; print('attention-docs-ok')"
  EXPECT: attention-docs-ok
  EVIDENCE: attention-docs-ok

- [x] G12: The complete automated test suite passes.
  CHECK: python -m pytest -q
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .....................................................                    [100%] | 53 passed in 5.70s
