# Gates: Phase 2 — Adversarial training, monitoring, and artifacts

Scope: Implement and verify the dual-phase vanilla GAN training loop, reproducible experiment controls, metric logging, sample visualization, checkpointing, and a successful MNIST training run.

- [x] G1: The training module exposes configuration, loss helpers, a trainable loop, and a command-line entry point.
  CHECK: python -c "from src.gan.train import TrainConfig, compute_discriminator_loss, compute_generator_loss, train_gan, main; assert callable(train_gan) and callable(main); print('training-api-ok')"
  EXPECT: training-api-ok
  EVIDENCE: training-api-ok

- [x] G2: The discriminator loss detaches fake images so its backward pass cannot populate generator gradients.
  CHECK: python -m pytest -q tests/test_training.py -k discriminator_loss_does_not_backpropagate_into_generator
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .                                                                        [100%] | 1 passed, 8 deselected in 3.36s

- [x] G3: The generator uses the non-saturating target-one objective and the discriminator uses real/fake BCE targets.
  CHECK: python -m pytest -q tests/test_training.py -k loss_targets
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .                                                                        [100%] | 1 passed, 8 deselected in 1.88s

- [x] G4: A one-epoch synthetic training run updates both models, records finite metrics, and writes CSV/JSON history.
  CHECK: python -m pytest -q tests/test_training.py -k one_epoch_training_run
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .                                                                        [100%] | 1 passed, 8 deselected in 2.49s

- [x] G5: Fixed-noise sample grids are saved before training and at configured epoch intervals.
  CHECK: python -m pytest -q tests/test_training.py -k saves_sample_grids
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .                                                                        [100%] | 1 passed, 8 deselected in 2.49s

- [x] G6: Generator, discriminator, and resumable training checkpoints are written with epoch and configuration metadata.
  CHECK: python -m pytest -q tests/test_training.py -k saves_checkpoints
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .                                                                        [100%] | 1 passed, 8 deselected in 2.59s

- [x] G7: Training writes a loss/score plot and a labeled epoch-progression image.
  CHECK: python -m pytest -q tests/test_training.py -k saves_training_figures
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .                                                                        [100%] | 1 passed, 8 deselected in 2.57s

- [x] G8: The training loop runs on CPU and CUDA when available using the same code path.
  CHECK: python -m pytest -q tests/test_training.py -k device
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: ..                                                                       [100%] | 2 passed, 7 deselected in 2.93s

- [x] G9: The CLI exposes dataset, epoch, device, optimizer, sampling, checkpoint, and seed controls.
  CHECK: python -c "from src.gan.train import build_parser; parser=build_parser(); options={action.dest for action in parser._actions}; required={'dataset','epochs','device','lr_g','lr_d','sample_interval','checkpoint_interval','seed','output_dir'}; assert required <= options, required-options; print('training-cli-ok')"
  EXPECT: training-cli-ok
  EVIDENCE: training-cli-ok

- [x] G10: The complete automated test suite passes.
  CHECK: python -m pytest -q
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: .....................................                                    [100%] | 37 passed in 3.81s

- [x] G11: A full MNIST run completes with finite metrics and produces checkpoints, sample grids, a progression figure, and loss curves.
  CHECK: python -c "from pathlib import Path; import json, math; root=Path('outputs/gan_mnist'); history=json.loads((root/'history.json').read_text()); assert history and all(math.isfinite(row['loss_d']) and math.isfinite(row['loss_g']) for row in history); required=[root/'checkpoints/G.pt',root/'checkpoints/D.pt',root/'checkpoints/checkpoint.pt',root/'figures/loss_curves.png',root/'figures/progression.png']; required += list((root/'samples').glob('epoch_*.png')); missing=[str(path) for path in required if not path.exists()]; assert not missing, missing; print(f'mnist-run-ok epochs={len(history)}')"
  EXPECT: /mnist-run-ok epochs=[1-9][0-9]*/
  EVIDENCE: mnist-run-ok epochs=50

- [x] G12: The final MNIST sample grid contains diverse, recognizable handwritten digits rather than constant images or obvious mode collapse.
  EVIDENCE: Visual inspection of `report/figures/gan_samples.png` (copied from epoch 50) shows varied, recognizable digit strokes across multiple classes, with no constant-image or single-class collapse.
