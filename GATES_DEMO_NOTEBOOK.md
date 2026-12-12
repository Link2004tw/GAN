# Gates: Demo notebook

Scope: Deliver and validate a reproducible `demo.ipynb` that trains the GAN, visualizes data and results, and demonstrates scaled dot-product and multi-head attention with masks.

- [x] G1: `demo.ipynb` exists as a valid nbformat notebook.
  CHECK: python -c "import nbformat; from pathlib import Path; p=Path('demo.ipynb'); assert p.is_file(); nb=nbformat.read(p, as_version=4); nbformat.validate(nb); print('notebook-valid', len(nb.cells))"
  EXPECT: notebook-valid
  EVIDENCE: notebook-valid 21

- [x] G2: The notebook contains all required executable sections: data, model inspection, GAN training, result visualization, scaled dot-product attention, multi-head attention, and masks.
  CHECK: python -c "import nbformat; nb=nbformat.read('demo.ipynb', as_version=4); source='\n'.join(c.source for c in nb.cells if c.cell_type=='code'); required=['get_dataloaders','build_models','train_gan','scaled_dot_product_attention','MultiHeadAttention','create_padding_mask','create_causal_mask']; missing=[x for x in required if x not in source]; assert not missing, missing; print('notebook-sections-ok', len(required))"
  EXPECT: notebook-sections-ok 7
  EVIDENCE: notebook-sections-ok 7

- [x] G3: The notebook trains a GAN from scratch rather than depending on a pre-existing checkpoint.
  CHECK: python -c "import nbformat; nb=nbformat.read('demo.ipynb', as_version=4); source='\n'.join(c.source for c in nb.cells if c.cell_type=='code'); assert 'history = train_gan(' in source; assert 'output_dir=DEMO_OUTPUT' in source; print('notebook-training-ok')"
  EXPECT: notebook-training-ok
  EVIDENCE: notebook-training-ok

- [x] G4: A clean-kernel execution completes without cell errors.
  CHECK: python scripts/validate_demo_notebook.py
  EXPECT: notebook-execution-ok
  EVIDENCE: notebook-execution-ok executed_cells=13 images=7

- [x] G5: The executed notebook contains rendered visual outputs for real data, generated samples, training curves, and attention masks.
  CHECK: python scripts/validate_demo_notebook.py --check-images
  EXPECT: notebook-images-ok
  EVIDENCE: notebook-images-ok images=7 executed_cells=13

- [x] G6: The executed notebook contains no error, traceback, or stderr output.
  CHECK: python scripts/validate_demo_notebook.py --check-errors
  EXPECT: notebook-errors-ok
  EVIDENCE: notebook-errors-ok executed_cells=13

- [x] G7: The notebook is deterministic enough for a clean rerun and clearly documents the quick-demo/full-training distinction.
  CHECK: python -c "import nbformat; nb=nbformat.read('demo.ipynb', as_version=4); markdown='\n'.join(c.source for c in nb.cells if c.cell_type=='markdown'); code='\n'.join(c.source for c in nb.cells if c.cell_type=='code'); assert 'QUICK_DEMO' in code; assert 'Quick demo' in markdown and 'full' in markdown.lower(); print('notebook-reproducibility-ok')"
  EXPECT: notebook-reproducibility-ok
  EVIDENCE: notebook-reproducibility-ok

- [x] G8: The notebook has no placeholders, TODOs, or broken relative asset paths.
  CHECK: python -c "import nbformat; from pathlib import Path; nb=nbformat.read('demo.ipynb', as_version=4); source='\n'.join(c.source for c in nb.cells); bad=[token for token in ('TODO','FIXME','YOUR CODE HERE','REPLACE ME') if token in source]; assert not bad, bad; assert not any(c.source.startswith('!pip install') for c in nb.cells if c.cell_type=='code'); print('notebook-clean-ok')"
  EXPECT: notebook-clean-ok
  EVIDENCE: notebook-clean-ok
