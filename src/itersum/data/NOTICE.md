# Bundled tiktoken encodings

`cl100k_base.tiktoken` and `o200k_base.tiktoken` are the BPE vocabulary files
distributed by openai/tiktoken (MIT License), downloaded from
`https://openaipublic.blob.core.windows.net/encodings/` on 2026-12-23.

SHA-256:

- `cl100k_base.tiktoken`: 223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7
- `o200k_base.tiktoken`: 446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d

Bundling makes token counting fully offline (A3): no runtime downloads, no
network dependency in the base install. Pattern strings and special tokens
match tiktoken_ext/openai_public exactly, so counts equal
`tiktoken.get_encoding(...)` results.
