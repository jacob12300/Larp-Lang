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

## LARP (M1)

Stage-1 checker (`src/check.rs`), flat typed SSA IR (`src/ir.rs`) and the
C11 emitter oracle (`src/emit_c.rs`, `--emit=c`) landed in M1.

## LARP (M2)

Native x86-64 backend (`src/x64.rs`, `src/regalloc.rs`, `src/elf.rs`):
`larp build file [-o out] [--freestanding] [--entry NAME]` emits a static
ELF64 executable (minimal program: 239 bytes) with no libc — `_start` runs
inline `(check ...)` forms, calls the entry, and `exit_group`s its result.
Traps exit with codes 101 (overflow), 102 (div-by-zero), 103 (bounds),
104 (failed check). Unreachable functions are dropped (BFS GC from the
entry + checks). Heap allocation is a raw `mmap` stub. `larp run --native`
builds and executes the native binary; plain `larp run` still uses the
C11 oracle. Validated by `tests/m2.rs` (40 tests total with M0/M1),
including a 1200-case differential fuzzer against the C oracle.
