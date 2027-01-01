<!--
Guidance for every pull request in this repository.

1. Atomic scope rule: one pull request is one single feature update OR one single bug fix. Never bundle unrelated changes.
2. Branch naming: `type/short-kebab-slug` where `type` is one of feat, fix, chore, refactor, docs, test, ci.
3. Conventional PR title: `type(scope): imperative concise summary`, 72 characters or fewer, lowercase imperative, no trailing period.
4. Fill in all five mandatory sections and check each checklist item only after the required gates pass.
-->

## Summary

- [1-3 concise bullets describing the single atomic feature or bug fix and why it matters]

## Scope & Non-Goals

- Touched files/crates: `[exact paths]`
- Out of scope: `[explicit non-goals]`

## Design / Root Cause

- [Concrete architectural invariants or bug root cause; schema/contract version impact if any]

## Verification

Run all six required gates locally and record the observed results:

- [ ] `bash scripts/arch_lint.sh`
- [ ] `sha256sum -c .siftrun-eval.sha256`
- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets --locked -- -D warnings` (default and `--all-features`)
- [ ] `cargo test --workspace --locked` (default and `--all-features`)
- [ ] `bash scripts/rsi_eval.sh --verify-gates`

## Checklist

- [ ] Single atomic feature update or single bug fix
- [ ] Zero comments in `.rs` files (`SR001`)
- [ ] No gitignored local or internal files tracked in git (verified by SR006 and .gitignore)
- [ ] Zero personal PII or machine-specific paths
- [ ] Compliant with `AGENTS.md` Rules 1-4
