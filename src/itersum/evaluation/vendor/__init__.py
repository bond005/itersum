"""Vendored third-party model code, reviewed and pinned (H9-D2).

``new_impl`` holds the Apache-2.0 GTE encoder implementation required by
``Alibaba-NLP/gte-multilingual-base`` (``model_type="new"``). It is imported
directly so that no remote code runs and ``trust_remote_code`` stays off.

Review notes (2026-12-31, bond005):
- Upstream repo ``Alibaba-NLP/new-impl``, revision
  ``40ced75c3017eb27626c9d4ea981bde21a2662f4``; ``configuration.py`` is
  byte-identical to that revision (SHA-256
  ``3411088045ffb8a9a0aa9936eae275896b39983a2ee5b08f091b44e6289e4fe4``);
  ``modeling.py`` is the upstream file plus one documented patch below
  (upstream SHA-256 ``374670b416fcc82f081c9cd28b5fd61c2bd91bbe18eb4798fcc48a81f9c250a0``).
- License: Apache-2.0. Self-contained: only torch and transformers imports.
  No network access, ``eval``/``exec``, file writes or telemetry.
- ``NewModel.forward`` returns ``hidden_states`` with the embedding output at
  index 0 and layers 1..12 after it (standard transformers convention);
  ``NewPreTrainedModel.config_class = NewConfig`` means ``from_pretrained``
  uses the local configuration and never the ``auto_map`` entries.
- Attention uses the plain matmul path by default; xformers is optional and
  guarded. No flash-attention hard dependency.

Patch record (``modeling.py`` only):
1. ``NewPreTrainedModel.get_extended_attention_mask`` — transformers ≥5
   removed ``ModuleUtilsMixin.get_extended_attention_mask``; the added method
   is the encoder-side equivalent of the 4.x implementation (2-D padding
   mask, ``(1 − mask) · finfo.min``). The call site in ``NewModel.forward``
   is untouched. Verified with transformers 5.27.1.
"""
