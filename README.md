# Larp-Lang

## LARP (M0)

Two-stage systems Lisp, zero-dependency Rust, single Cargo crate (`larp`).

M0 scope: `.lrp` reader (`src/sexpr.rs`), Stage-0 W7-capability evaluator
with macro expansion, provenance spans, and hard fuel (`src/eval.rs`),
thin CLI (`src/main.rs`). Stage-1 forms (`type`, named `fn`, `const`,
`ext`, `#(...)`, `#raw{...}`) parse/print/preserve only.

## Usage

    cargo test
    cargo run -- parse  examples/ground-truth.lrp
    cargo run -- fmt    examples/ground-truth.lrp
    cargo run -- expand examples/ground-truth.lrp
    cargo run -- eval   file.lrp

Errors are one pipe-delimited line: `ERR|E0xx|<file>:<line>:<col>|<rule>|<msg>`.
Macro-expansion errors `+`-join definition/call-site locations onto the
location field. Deferred to M1: Stage-1 checking/codegen, real `?` Result
propagation, `~`/`^` exclusivity/linearity enforcement, checked arithmetic.
