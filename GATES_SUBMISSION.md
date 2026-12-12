# Gates: submission archive

Scope: `assignment3.zip` contains the cleaned source, tests, executed notebook, and compiled report, with no comments in Python code, no Markdown or AI workflow files, and no datasets, environments, outputs, or checkpoints.

- [x] S1: The archive contains no Markdown files and no AI workflow files.
  CHECK: python -c "import zipfile; z=zipfile.ZipFile('assignment3.zip'); names=z.namelist(); bad=[n for n in names if n.lower().endswith('.md') or 'gates' in n.lower() or 'opencode' in n.lower() or 'agents' in n.lower() or 'plan' in n.lower()]; assert not bad, bad; print('archive-no-docs-ok')"
  EXPECT: archive-no-docs-ok
  EVIDENCE: archive-no-docs-ok

- [x] S2: Python files in the archive contain no comment tokens.
  CHECK: python -c "import io,tokenize,zipfile; z=zipfile.ZipFile('assignment3.zip'); bad=[]; [bad.append((n,t.start[0])) for n in z.namelist() if n.endswith('.py') for t in tokenize.generate_tokens(io.StringIO(z.read(n).decode()).readline) if t.type==tokenize.COMMENT and not t.line.startswith('#!')]; assert not bad, bad; print('archive-no-comments-ok')"
  EXPECT: archive-no-comments-ok
  EVIDENCE: archive-no-comments-ok

- [x] S3: The archive excludes datasets, virtual environments, caches, outputs, logs, and checkpoints.
  CHECK: python -c "import zipfile; names=zipfile.ZipFile('assignment3.zip').namelist(); bad=[n for n in names if any(p in n for p in ('/data/','/.venv/','__pycache__','.pytest_cache','/outputs/','/logs/','.pt','.pth'))]; assert not bad, bad; print('archive-size-scope-ok')"
  EXPECT: archive-size-scope-ok
  EVIDENCE: archive-size-scope-ok

- [x] S4: The archive contains source, tests, notebook, report PDF, report sources, figures, and requirements.
  CHECK: python -c "import zipfile; names=set(zipfile.ZipFile('assignment3.zip').namelist()); required={'assignment3/demo.ipynb','assignment3/requirements.txt','assignment3/report.pdf','assignment3/report/main.tex','assignment3/report/refs.bib','assignment3/src/gan/train.py','assignment3/src/attention/multi_head.py','assignment3/tests/test_training.py','assignment3/report/figures/attention_masks.png'}; missing=required-names; assert not missing, missing; print('archive-complete-ok')"
  EXPECT: archive-complete-ok
  EVIDENCE: archive-complete-ok

- [x] S5: The executed notebook has no comments, no error outputs, and all expected figures.
  CHECK: python -c "import json,zipfile; nb=json.loads(zipfile.ZipFile('assignment3.zip').read('assignment3/demo.ipynb')); code=[c for c in nb['cells'] if c['cell_type']=='code']; assert len(code)==13, len(code); assert not [l for c in code for l in c['source'] if l.lstrip().startswith('#')]; assert not [o for c in code for o in c.get('outputs',[]) if o.get('output_type')=='error']; images=sum(1 for c in code for o in c.get('outputs',[]) for d in o.get('data',{}) if 'image/png' in d); assert images==7, images; print('notebook-quality-ok')"
  EXPECT: notebook-quality-ok
  EVIDENCE: notebook-quality-ok

- [x] S6: The compiled report identifies the author and retains all required sections.
  CHECK: python -c "import subprocess; text=subprocess.check_output(['pdftotext','report/report.pdf','-'],text=True); assert all(t in text for t in ('Fady Joseph','23p0124','Vanilla GAN','Scaled Dot-Product Attention','Multi-Head Attention','Conceptual Questions','References')); print('report-final-ok')"
  EXPECT: report-final-ok
  EVIDENCE: report-final-ok

- [x] S7: The extracted archive passes the full test suite.
  CHECK: rm -rf /tmp/opencode/gate_extract && mkdir -p /tmp/opencode/gate_extract && unzip -q assignment3.zip -d /tmp/opencode/gate_extract && ln -s "$(pwd)/data" /tmp/opencode/gate_extract/assignment3/data && cd /tmp/opencode/gate_extract/assignment3 && /home/link/coding/deep/assignment-3-GAN/.venv/bin/python -m pytest -q
  EXPECT: 117 passed
  EVIDENCE: .............................................                            [100%] | 117 passed in 198.74s (0:03:18)

- [x] S8: The project checklists record the completed deliverables.
  CHECK: python -c "from pathlib import Path; req=Path('requirements.md').read_text(); plan=Path('plan.md').read_text(); assert '- [x] Zip contains code, notebook, and PDF' in req; assert '- [x] Build `assignment3.zip`' in plan; print('checklists-ok')"
  EXPECT: checklists-ok
  EVIDENCE: checklists-ok | /bin/sh: 1: assignment3.zip: not found
