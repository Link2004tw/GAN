# Gates: GAN quality improvements (config, resume, evaluation, sweep, conv variant)

Scope: Persist all architecture/training flags in the saved config, add resumable checkpoints,
build an offline quantitative evaluation module, run a controlled hyperparameter sweep with
multi-seed confirmation, add an optional DCGAN-style convolutional variant, and compare it
head-to-head against the tuned MLP baseline.

Out of scope for this phase (explicitly deferred): `demo.ipynb` and the LaTeX report/PDF.

---

## Group 1 — Configuration & reproducibility infrastructure

- [x] G1: `TrainConfig` persists every architecture and training flag that changes model behaviour
  (`architecture`, `generator_batch_norm`, `discriminator_dropout`,
  `discriminator_spectral_norm`, `generator_steps`,
  `freeze_generator_bn_during_d_step`, `generator_ema_decay`, `lr_decay`,
  `lr_decay_start`) and `config.json` round-trips them.
  CHECK: python -c "import json; from pathlib import Path; c=json.loads(Path('outputs/best_mlp_ema_cosine/config.json').read_text()); fields={'architecture','generator_batch_norm','discriminator_dropout','discriminator_spectral_norm','generator_steps','freeze_generator_bn_during_d_step','generator_ema_decay','lr_decay','lr_decay_start'}; missing=fields-set(c); assert not missing, missing; print('config-fields-ok')"
  EXPECT: config-fields-ok
  EVIDENCE: config-fields-ok (best_mlp_ema_cosine)

- [x] G2: A saved training checkpoint can be reloaded into models + both optimizers, and training
  resumes from the stored epoch instead of restarting at epoch 1.
  CHECK: python -m pytest -q tests/test_resume_and_steps.py -k resume
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: 6 passed in 5.42s (tests/test_resume_and_steps.py)

- [x] G3: `generator_steps=N` performs exactly N generator updates per discriminator update.
  CHECK: python -m pytest -q tests/test_resume_and_steps.py -k generator_steps
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: 2 passed in 4.96s (tests/test_resume_and_steps.py)

- [x] G4: `freeze_generator_bn_during_d_step=True` leaves the generator's BatchNorm running
  statistics unchanged by the discriminator pass (only the generator pass updates them).
  CHECK: python -m pytest -q tests/test_resume_and_steps.py -k freeze_generator_bn
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: 1 passed in 4.88s (tests/test_resume_and_steps.py)

## Group 2 — Quantitative evaluation (offline)

- [x] G5: `src/gan/evaluate.py` computes a ResNet-18 feature-space Fréchet distance between
  generated samples and real MNIST images, using only locally cached weights (no network access).
  CHECK: python -m pytest -q tests/test_evaluate.py -k "frechet or precision"
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: 4 passed in 150.11s (tests/test_evaluate.py)

- [x] G6: `src/gan/evaluate.py` computes classifier-based metrics on generated samples
  (top-1 agreement with a trained MNIST classifier, mean confidence, predicted-class histogram).
  CHECK: python -m pytest -q tests/test_evaluate.py -k classifier
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: 3 passed in 149.87s (tests/test_evaluate.py)

- [x] G7: `src/gan/evaluate.py` computes diversity metrics (mean pairwise distance and a
  feature-space nearest-neighbour coverage statistic) that detect mode collapse.
  CHECK: python -m pytest -q tests/test_evaluate.py -k diversity
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: 2 passed in 149.63s (tests/test_evaluate.py)

- [x] G8: The MNIST classifier used by the evaluation reaches >98% test accuracy.
  CHECK: python -c "import json; from pathlib import Path; p=Path('outputs/evaluation/mnist_classifier_metrics.json'); assert p.is_file(); d=json.loads(p.read_text()); accs=[v['test_accuracy'] for v in d.values()]; assert min(accs)>0.98, accs; print('classifier-acc-ok', [round(a,4) for a in accs])"
  EXPECT: classifier-acc-ok
  EVIDENCE: classifier-acc-ok [0.9891, 0.9906]

- [x] G9: The evaluation CLI writes a per-run `metrics.json` and appends a row to a shared
  `results.csv` comparison table.
  CHECK: python -c "from pathlib import Path; import csv; p=Path('outputs/evaluation/results.csv'); assert p.is_file(); rows=list(csv.DictReader(p.open())); assert len(rows)>=1, len(rows); need={'run_name','frechet_resnet18','classifier_top1','mean_confidence','mode_coverage','pairwise_distance'}; assert need <= set(rows[0]), need-set(rows[0]); print('results-csv-ok rows='+str(len(rows)))"
  EXPECT: results-csv-ok
  EVIDENCE: results-csv-ok rows=28 (single-seed sweep, intermediate checkpoints, seed confirmations, and follow-up runs)

## Group 3 — Controlled hyperparameter sweep

- [x] G10: Experiments A–H (see `sweep_plan.md`) all completed, each with a recorded final
  `metrics.json` produced by the evaluation CLI.
  CHECK: python -c "import json; from pathlib import Path; names=['A_label_smoothing','B_lr_d_1e4','C_lr_d_5e5','D_generator_steps_2','E_epochs_100','F_dropout_0.1','G_latent_128','H_freeze_bn_d_step']; root=Path('outputs/evaluation'); missing=[n for n in names if not (root/n/'metrics.json').is_file()]; assert not missing, missing; print('sweep-complete-ok', len(names))"
  EXPECT: sweep-complete-ok 8
  EVIDENCE: sweep-complete-ok 8 (A–H complete and evaluated; H_freeze_bn_d_step also completed)

- [x] G11: The two best sweep configurations were re-run on 3 seeds each and their metric
  distributions are reported as mean ± std in `outputs/evaluation/sweep_summary.json`.
  CHECK: python -c "import json; from pathlib import Path; p=Path('outputs/evaluation/sweep_summary.json'); assert p.is_file(); d=json.loads(p.read_text()); best=d['best_configs']; assert len(best)>=2, best; assert all(len(v['seeds'])==3 and 'mean' in v and 'std' in v for v in best.values()), best; print('multiseed-ok', list(best))"
  EXPECT: multiseed-ok
  EVIDENCE: multiseed-ok ['conv_architecture', 'best_mlp_ema_cosine'] (Conv 0.545 ± 0.021; MLP 2.322 ± 0.210)

- [x] G12: The sweep summary names a single recommended configuration and the evidence supports it
  (best or statistically tied-best on the primary image-quality metric).
  CHECK: python -c "import json; from pathlib import Path; d=json.loads(Path('outputs/evaluation/sweep_summary.json').read_text()); assert d.get('recommended') and d['recommended'] in d['best_configs'], d.get('recommended'); print('recommended-ok', d['recommended'])"
  EXPECT: recommended-ok
  EVIDENCE: recommended-ok conv_architecture

## Group 4 — Convolutional variant

- [x] G13: `ConvGenerator` maps `[B, 100]` noise to bounded `[B, 1, 28, 28]` images and
  `ConvDiscriminator` maps images to `[B, 1]` raw logits, with no sigmoid in the output path.
  CHECK: python -m pytest -q tests/test_gan_shapes.py -k conv
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: 6 passed in 1.14s (tests/test_gan_shapes.py)

- [x] G14: The convolutional variant is selectable from the CLI (`--architecture conv`), trains
  end-to-end, and writes the same artifact set as the MLP variant.
  CHECK: python -c "from pathlib import Path; import json; root=Path('outputs/conv_architecture'); assert (root/'summary.json').is_file(); assert (root/'checkpoints'/'G.pt').is_file(); s=json.loads((root/'summary.json').read_text()); assert s['config']['architecture']=='conv', s['config']; print('conv-run-ok')"
  EXPECT: conv-run-ok
  EVIDENCE: conv-run-ok (outputs/conv_architecture, Fréchet 0.557)

- [x] G15: A head-to-head MLP-vs-convolution comparison is recorded in
  `outputs/evaluation/sweep_summary.json` under `architecture_comparison`.
  CHECK: python -c "import json; from pathlib import Path; d=json.loads(Path('outputs/evaluation/sweep_summary.json').read_text()); ac=d['architecture_comparison']; assert {'mlp','conv'} <= set(ac), ac; assert all('frechet_resnet18' in v for v in ac.values()), ac; print('arch-comparison-ok', list(ac))"
  EXPECT: arch-comparison-ok
  EVIDENCE: arch-comparison-ok ['mlp', 'conv'] (ResNet-18: MLP 2.408, Conv 0.557)

## Group 5 — Finalisation

- [x] G16: `outputs/evaluation/best_checkpoint.json` identifies the single best checkpoint across
  all evaluated runs, selected by the primary image-quality metric.
  CHECK: python -c "import json; from pathlib import Path; d=json.loads(Path('outputs/evaluation/best_checkpoint.json').read_text()); assert d.get('run_name') and d.get('checkpoint_path'), d; assert Path(d['checkpoint_path']).is_file(), d['checkpoint_path']; print('best-checkpoint-ok', d['run_name'])"
  EXPECT: best-checkpoint-ok
  EVIDENCE: best-checkpoint-ok conv_spectral_norm_ema_ema (ResNet-18 Fréchet 0.503)

- [x] G17: A latent-interpolation figure showing a smooth transition between generated samples
  is written to `report/figures/gan_latent_interpolation.png`.
  CHECK: python -c "from pathlib import Path; p=Path('report/figures/gan_latent_interpolation.png'); assert p.is_file() and p.stat().st_size>10000, p.stat().st_size if p.exists() else 'missing'; print('interpolation-ok', p.stat().st_size)"
  EXPECT: interpolation-ok
  EVIDENCE: interpolation-ok 18611

- [x] G18: The README documents the new CLI flags, the recommended configuration, and the
  measured (not stale) reference metrics.
  CHECK: python -c "from pathlib import Path; t=Path('README.md').read_text(); need=['--architecture','--generator-steps','--resume','outputs/evaluation/results.csv']; missing=[n for n in need if n not in t]; assert not missing, missing; import json; s=json.loads(Path('outputs/gan_mnist_batchnorm/summary.json').read_text()); f=s['final_metrics']; assert f\"{f['loss_d']:.4f}\" in t, f; print('readme-ok')"
  EXPECT: readme-ok
  EVIDENCE: readme-ok

- [x] G19: The complete automated test suite passes.
  CHECK: python -m pytest -q
  EXPECT: /[1-9][0-9]* passed/
  EVIDENCE: 117 passed in 163.23s (python -m pytest -q)

- [x] G20: No placeholder, stub, or TODO implementation remains in the touched source files.
  CHECK: python -c "from pathlib import Path; files=['src/gan/train.py','src/gan/models.py','src/gan/evaluate.py','src/gan/classifier.py','src/gan/interpolate.py','scripts/run_sweep.py','scripts/analyze_sweep.py']; bad=[]; [bad.append((f, i+1, line.strip())) for f in files for i, line in enumerate(Path(f).read_text().splitlines()) if any(m in line for m in ('TODO','FIXME','NotImplementedError','pass  #'))]; assert not bad, bad; print('no-stubs-ok')"
  EXPECT: no-stubs-ok
  EVIDENCE: no-stubs-ok

## Group 6 — Higher-capacity robustness metric

- [x] G21: The evaluator supports pretrained ResNet-50 features without changing
  the existing ResNet-18 default, and writes the backbone-specific
  `frechet_resnet50` metric.
  CHECK: python -c "import json; from pathlib import Path; d=json.loads(Path('outputs/evaluation_resnet50/conv_spectral_norm_ema_ema/metrics.json').read_text()); assert d['feature_extractor']=='resnet50', d; assert 'frechet_resnet50' in d, d; print('resnet50-eval-ok', round(d['frechet_resnet50'],3))"
  EXPECT: resnet50-eval-ok
  EVIDENCE: resnet50-eval-ok 3220.368 (best checkpoint)

- [x] G22: ResNet-50 results are ranked in a separate feature space and retain
  the convolutional architecture as the recommended configuration.
  CHECK: python -c "import csv,json; from pathlib import Path; p=Path('outputs/evaluation_resnet50/sweep_summary.json'); d=json.loads(p.read_text()); assert d['primary_metric']=='frechet_resnet50', d; assert d['recommended']=='conv_architecture', d; rows=list(csv.DictReader((p.parent/'results.csv').open())); assert len(rows)==9, len(rows); assert all(r['feature_extractor']=='resnet50' for r in rows), rows; print('resnet50-summary-ok', d['recommended'], 'rows='+str(len(rows)))"
  EXPECT: resnet50-summary-ok
  EVIDENCE: resnet50-summary-ok conv_architecture rows=9
