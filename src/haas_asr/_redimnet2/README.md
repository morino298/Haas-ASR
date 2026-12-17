# ReDimNet2 (copied code)

The speaker-embedding network behind Haas-ja-v1.5's target-speaker conditioning
(`haas_asr.speaker`): Palabra.ai's
[PalabraAI/redimnet2](https://github.com/PalabraAI/redimnet2) (Yakovlev and Okhotnikov,
arXiv 2603.11841), MIT licence (`LICENSE`).

- Copied from upstream commit `c5bbe0b76e37df698c403f8844e41304ceab6307`:
  `redimnet2/redimnet2.py` and the `redimnet2/layers/*.py` files the released model uses.
  Changes: the absolute `redimnet2.` imports read `haas_asr._redimnet2.`, and the
  torchaudio-based front ends (`layers/features.py`, `feat_type` `pt`, `pt_mel` and
  `pt_stft`) are left out, so the package does not depend on torchaudio. The released
  model uses the `tf` front end, which is included unchanged. Trailing whitespace and
  final newlines are normalised by the repository's commit hooks (`git diff -w` against
  upstream shows only the changes above).
- Not copied: upstream's `__init__.py` and `hubconf.py`, which download weights through
  `torch.hub`. Both `__init__.py` files here are empty: no code is downloaded, and the
  weights travel inside the model's `.nemo` file.
- The released model uses ReDimNet2-B6, the upstream release asset
  `b6-vb2+vox2+cnc2_v0-lm.pt` (SHA-256
  `287365f6f485b19e65e5176554f8f7123bfa8d85185f3d2c040eab51acec9868`).
- This folder is excluded from the package's lint and format rules (ruff), so it stays
  comparable with upstream.
