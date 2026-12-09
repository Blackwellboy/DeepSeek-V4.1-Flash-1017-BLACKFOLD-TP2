# Handoff for Aaron's agent

Written 9 Dec 2026, 10:47pm AEDT, when Aaron's Claude usage ran out. The master handoff (private) is Blackwellboy/qwen4-dense-weight-quant, branch `findings`, HANDOFF.md.

## What this repo is
The public recipe for BLACKFOLD: uncensored DeepSeek-V4.1-Flash-1017 on two DGX Sparks (TP2) with TensorFold's native Zig engine and the EXL3 2.9 bpw weights (HF BlackwellBoy/DeepSeek-V4.1-Flash-1017-BLACKFOLD-EXL3-2.9bpw-TP2, gated).

## Current state
- main `2a9477a` is what's published. The maintainer's pair runs it live.
- Private improvement notes live in a separate private repo (blackfold-research).

## Open PRs
- **#4** `fix/neon-review-2026-12-08`: deploy, tools and docs fixes from the 8 Dec code review. Draft, unmerged. Merge together with the private keeper fix (blackfold-research #13).

## What's running
The maintainer's own two Sparks serve this recipe. Don't restart them without Aaron's yes.

## Next steps
1. Aaron reviews and merges #4.
2. Prefill overlap (candidate 7) may come here later if its A/B on the Sparks wins.

## Rules
- Nothing new goes public (merges to main, releases, PyPI, posts) without Aaron's explicit yes.
- No secrets, private hostnames, IPs or home paths in this repo. Run the secret scan / sanitizer before any push.
- Quote measured numbers only, and say how they were measured.
- Never delete the BLACKFOLD weights.
