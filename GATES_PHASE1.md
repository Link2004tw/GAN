# Gates: Phase 1 — Vanilla GAN architecture

Scope: Implement configurable, documented PyTorch Generator and Discriminator modules with stable initialization, correct output shapes/ranges, and verified parameter counts.

- [x] G1: The GAN model module exposes importable `Generator` and `Discriminator` classes.
  CHECK: python -c "from src.gan.models import Generator, Discriminator; assert Generator.__name__ == 'Generator'; assert Discriminator.__name__ == 'Discriminator'; print('gan-models-import-ok')"
  EXPECT: gan-models-import-ok
  EVIDENCE: gan-models-import-ok

- [x] G2: The default Generator maps `[B, 100]` noise to bounded `[B, 1, 28, 28]` images.
  CHECK: python -c "import torch; from src.gan.models import Generator; model=Generator(); output=model(torch.randn(16,100)); assert output.shape == (16,1,28,28), output.shape; assert output.min() >= -1.0 and output.max() <= 1.0; print('generator-shape-range-ok')"
  EXPECT: generator-shape-range-ok
  EVIDENCE: generator-shape-range-ok

- [x] G3: The default Discriminator maps `[B, 1, 28, 28]` images to one raw logit per sample.
  CHECK: python -c "import torch; from src.gan.models import Discriminator; model=Discriminator(); output=model(torch.randn(16,1,28,28)); assert output.shape == (16,1), output.shape; assert not any(isinstance(layer, torch.nn.Sigmoid) for layer in model.modules()); print('discriminator-logits-ok')"
  EXPECT: discriminator-logits-ok
  EVIDENCE: discriminator-logits-ok

- [x] G4: Latent size, image size, hidden sizes, internal activation, BatchNorm, and dropout are configurable.
  CHECK: python -c "import torch; from src.gan.models import Generator, Discriminator; generator=Generator(latent_dim=32,hidden_dims=(16,8),image_size=16,activation='relu',use_batch_norm=True); discriminator=Discriminator(image_size=16,hidden_dims=(8,4),activation='relu',dropout=0.1); generated=generator(torch.randn(8,32)); logits=discriminator(generated); assert generated.shape == (8,1,16,16); assert logits.shape == (8,1); assert any(isinstance(layer,torch.nn.BatchNorm1d) for layer in generator.modules()); print('configurable-models-ok')"
  EXPECT: configurable-models-ok
  EVIDENCE: configurable-models-ok

- [x] G5: Invalid model configurations fail early with descriptive errors.
  CHECK: python -m pytest -q tests/test_gan_shapes.py -k invalid_model_configurations
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .....                                                                    [100%] | 5 passed, 9 deselected in 0.96s

- [x] G6: Linear layers use documented N(0, 0.02) initialization and BatchNorm parameters use stable defaults.
  CHECK: python -c "import torch; from src.gan.models import Generator; generator=Generator(use_batch_norm=True); linear=[m for m in generator.modules() if isinstance(m,torch.nn.Linear)]; batch_norm=[m for m in generator.modules() if isinstance(m,torch.nn.BatchNorm1d)]; assert linear and batch_norm; assert all(torch.count_nonzero(layer.bias) == 0 for layer in linear); assert all(torch.equal(layer.weight,torch.ones_like(layer.weight)) and torch.count_nonzero(layer.bias) == 0 for layer in batch_norm); assert all(torch.isfinite(layer.weight).all() for layer in linear); print('weight-init-ok')"
  EXPECT: weight-init-ok
  EVIDENCE: weight-init-ok

- [x] G7: The documented default architecture has the expected trainable parameter counts.
  CHECK: python -c "from src.gan.models import Generator, Discriminator; from src.gan.utils import count_parameters; generator_count=count_parameters(Generator()); discriminator_count=count_parameters(Discriminator()); assert generator_count == 1486352, generator_count; assert discriminator_count == 1460225, discriminator_count; print(f'parameter-counts-ok generator={generator_count} discriminator={discriminator_count}')"
  EXPECT: parameter-counts-ok
  EVIDENCE: parameter-counts-ok generator=1486352 discriminator=1460225

- [x] G8: Discriminator logits are directly compatible with `BCEWithLogitsLoss`.
  CHECK: python -c "import torch; from src.gan.models import Discriminator; logits=Discriminator()(torch.randn(12,1,28,28)); loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.ones(12,1)); assert torch.isfinite(loss); print('bce-with-logits-ok')"
  EXPECT: bce-with-logits-ok
  EVIDENCE: bce-with-logits-ok

- [x] G9: The complete automated test suite passes.
  CHECK: python -m pytest -q
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: ............................                                             [100%] | 28 passed in 3.69s

- [x] G10: All Phase 1 Python sources compile without syntax errors.
  CHECK: python -c "import compileall; assert compileall.compile_dir('src', quiet=1); assert compileall.compile_dir('tests', quiet=1); print('phase1-compile-ok')"
  EXPECT: phase1-compile-ok
  EVIDENCE: phase1-compile-ok

- [x] G11: README documents model construction, output semantics, and parameter counts.
  CHECK: python -c "from pathlib import Path; text=Path('README.md').read_text(); required=['from src.gan.models import Generator, Discriminator','BCEWithLogitsLoss','1,486,352','1,460,225']; missing=[item for item in required if item not in text]; assert not missing, missing; print('model-docs-ok')"
  EXPECT: model-docs-ok
  EVIDENCE: model-docs-ok

- [x] G12: Both models support forward and backward execution on an available non-default device.
  CHECK: python -c "import torch; from src.gan.models import Generator, Discriminator; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); generator=Generator().to(device); discriminator=Discriminator().to(device); images=generator(torch.randn(8,100,device=device)); logits=discriminator(images); loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.ones_like(logits)); loss.backward(); assert images.device.type == device.type; print('device-transfer-ok', device)"
  EXPECT: device-transfer-ok
  EVIDENCE: device-transfer-ok cuda
