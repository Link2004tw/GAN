# Gates: Phase 0 — Environment, repository skeleton, seeding, and data loaders

Scope: Establish the project skeleton, reproducible environment metadata, deterministic seeding utilities, and normalized MNIST/Fashion-MNIST data loaders.

- [x] G1: The Phase 0 repository skeleton contains every required package, test, report, and output directory.
  CHECK: python -c "from pathlib import Path; required=['src/__init__.py','src/data.py','src/gan/__init__.py','src/gan/utils.py','src/attention/__init__.py','tests','report/figures','outputs']; missing=[p for p in required if not Path(p).exists()]; assert not missing, missing; print('phase0-skeleton-ok')"
  EXPECT: phase0-skeleton-ok
  EVIDENCE: phase0-skeleton-ok

- [x] G2: The active Python environment satisfies the assignment's minimum Python, PyTorch, and torchvision versions.
  CHECK: python -c "import sys, torch, torchvision; assert sys.version_info >= (3, 10), sys.version; assert torch.__version__.startswith('2.'), torch.__version__; print(f'environment-ok python={sys.version.split()[0]} torch={torch.__version__} torchvision={torchvision.__version__}')"
  EXPECT: environment-ok
  EVIDENCE: environment-ok python=3.14.10 torch=2.15.0+cu132 torchvision=0.29.2+cu132

- [x] G3: The seeding utility reproduces Python, NumPy, and PyTorch random streams across repeated calls.
  CHECK: python -c "import random, numpy as np, torch; from src.gan.utils import set_seed; set_seed(123); first=(random.random(), np.random.rand(), torch.rand(4).tolist()); set_seed(123); second=(random.random(), np.random.rand(), torch.rand(4).tolist()); assert first == second, (first, second); print('seed-check-ok')"
  EXPECT: seed-check-ok
  EVIDENCE: seed-check-ok

- [x] G4: The image transform maps black pixels to -1 and white pixels to +1.
  CHECK: python -c "import numpy as np, torch; from src.data import build_transform; transform=build_transform(); black=transform(np.zeros((28,28),dtype=np.uint8)); white=transform(np.full((28,28),255,dtype=np.uint8)); assert torch.isclose(black, torch.full_like(black,-1.0)).all(); assert torch.isclose(white, torch.full_like(white,1.0)).all(); print('normalization-ok')"
  EXPECT: normalization-ok
  EVIDENCE: normalization-ok

- [x] G5: Automated data tests verify loader shapes, normalization range, dataset selection, and deterministic train ordering.
  CHECK: python -m pytest -q tests/test_data.py
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: ........                                                                 [100%] | 8 passed in 2.01s

- [x] G6: All Phase 0 Python sources compile without syntax errors.
  CHECK: python -c "import compileall; assert compileall.compile_dir('src', quiet=1); assert compileall.compile_dir('tests', quiet=1); print('compile-ok')"
  EXPECT: compile-ok
  EVIDENCE: compile-ok

- [x] G7: Dependency and setup documentation declares the required packages and usable installation, test, and data commands.
  CHECK: python -c "from pathlib import Path; req=Path('requirements.txt').read_text(); readme=Path('README.md').read_text(); assert all(pkg in req for pkg in ['torch>=2.0','torchvision>=0.15','numpy>=1.24','matplotlib>=3.7','pytest>=7.4']); assert all(text in readme for text in ['pip install -r requirements.txt','pytest -q','MNIST']); print('documentation-ok')"
  EXPECT: documentation-ok
  EVIDENCE: documentation-ok

- [x] G8: The project ignores local datasets, generated outputs, checkpoints, environments, and Python caches so they cannot enter the final submission archive.
  CHECK: python -c "from pathlib import Path; text=Path('.gitignore').read_text(); required=['data/','outputs/','*.pt','*.pth','.venv/','__pycache__/']; missing=[item for item in required if item not in text]; assert not missing, missing; print('ignore-rules-ok')"
  EXPECT: ignore-rules-ok
  EVIDENCE: ignore-rules-ok

- [x] G9: The complete automated test suite passes.
  CHECK: python -m pytest -q
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: ..............                                                           [100%] | 14 passed in 3.41s

- [x] G10: Real MNIST and Fashion-MNIST caches produce correctly shaped, normalized image batches and labels.
  CHECK: python -c "from src.data import DataConfig, get_dataloaders; for_name=('mnist','fashion_mnist'); results=[]; [results.append((name, (lambda pair: (tuple(pair[0].shape), tuple(pair[1].shape), float(pair[0].min()), float(pair[0].max())))(next(iter(get_dataloaders(DataConfig(dataset=name, root='data', batch_size=8, test_batch_size=8, download=False))[0]))))) for name in for_name]; assert all(shape == (8,1,28,28) and labels == (8,) and low >= -1.0 and high <= 1.0 for _,(shape,labels,low,high) in results), results; print('real-datasets-ok', results)"
  EXPECT: real-datasets-ok
  EVIDENCE: real-datasets-ok [('mnist', ((8, 1, 28, 28), (8,), -1.0, 1.0)), ('fashion_mnist', ((8, 1, 28, 28), (8,), -1.0, 1.0))]
