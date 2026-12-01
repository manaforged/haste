# Benchmarks, compatibility, and verification

This document holds the full benchmark tables, compatibility matrix, environment variables, and verification commands for `haste`. Run `bash scripts/bench.sh all` to reproduce the build-speed, self-host, hot-reload, and AOT runtime numbers on your machine (pass `--long` for 4x compute iterations). Each run writes a receipt directory under `receipts/` with the commit, host, toolchain, and raw samples.

By default, `scripts/bench.sh` runs with `HASTE_BENCH_COLD=1`, which isolates `HASTE_HOME` and reports two distinct cold rows on `tests/diff` against a fresh `cargo` target directory: **Empty `HASTE_HOME`** (first command after install, including one-time stdlib indexing) and **First project build, stdlib indexed** (first build of a new project after stdlib indexing on `examples/hello`). Set `HASTE_BENCH_COLD=0` to reuse your existing `$HASTE_HOME` and print `Warm cache` rows instead.

## Build speed (`tests/diff`, bundled 144-case fixture, `HASTE_BENCH_COLD=1`)

Each row is the median, with the range, of 5 edits or 5 no-ops. Cold rows run once (`n=1`). Resident-daemon edits (`--daemon`) compare a warm background `haste serve` process against one-shot `cargo check` (using `rustup which cargo` so PATH shims do not skew the baseline). `Empty HASTE_HOME` includes one-time stdlib indexing.

Receipts: [`receipts/bench-all/20261130T150826Z-147bd901311b`](receipts/bench-all/20261130T150826Z-147bd901311b) (macOS ARM64, Apple M4, `haste` at `147bd901`) and [`receipts/bench-build/20261130T152502Z-e11c29c7d073`](receipts/bench-build/20261130T152502Z-e11c29c7d073) (Linux x86-64, Ryzen 9 9950X3D, `haste` at `e11c29c7`).

| Benchmark | Platform | haste | cargo | Speedup (higher = faster) |
| --- | --- | ---: | ---: | ---: |
| Single-line edit (`haste build --daemon` vs `cargo check`) | macOS ARM64 (`rustc 1.98.1`) | 7.1 ms (6.4–7.8) | 140 ms (139–141) | 19.8x |
| Single-line edit (`haste build` vs `cargo check`) | macOS ARM64 (`rustc 1.98.1`) | 78.4 ms (65.0–82.9) | 141 ms (140–147) | 1.8x |
| Single-line edit (`haste build -o` vs `cargo build`) | macOS ARM64 (`rustc 1.98.1`) | 141 ms (140–197) | 273 ms (270–292) | 1.9x |
| Unchanged no-op (`haste build` vs `cargo check`) | macOS ARM64 (`rustc 1.98.1`) | 2.6 ms (2.5–3.2) | 81.9 ms (81.3–84.0) | 31.3x |
| Empty `HASTE_HOME` (`haste build` vs `cargo check`) | macOS ARM64 (`rustc 1.98.1`) | 619 ms | 247 ms | 0.4x |
| Empty `HASTE_HOME` (`haste build -o` vs `cargo build`) | macOS ARM64 (`rustc 1.98.1`) | 804 ms | 562 ms | 0.7x |
| First project build, stdlib indexed (`haste build` vs `cargo check`) | macOS ARM64 (`rustc 1.98.1`) | 77.2 ms | 247 ms | 3.2x |
| First project build, stdlib indexed (`haste build -o` vs `cargo build`) | macOS ARM64 (`rustc 1.98.1`) | 255 ms | 562 ms | 2.2x |
| Single-line edit (`haste build --daemon` vs `cargo check`) | Linux x86-64 (`rustc 1.99.1`) | 6.0 ms (4.9–6.5) | 76.6 ms (74.1–77.4) | 12.7x |
| Single-line edit (`haste build` vs `cargo check`) | Linux x86-64 (`rustc 1.99.1`) | 105 ms (101–107) | 80.2 ms (76.3–85.0) | 0.8x |
| Single-line edit (`haste build -o` vs `cargo build`) | Linux x86-64 (`rustc 1.99.1`) | 192 ms (192–217) | 139 ms (134–141) | 0.7x |
| Unchanged no-op (`haste build` vs `cargo check`) | Linux x86-64 (`rustc 1.99.1`) | 0.6 ms (0.5–0.9) | 30.3 ms (29.6–32.1) | 52.1x |
| Empty `HASTE_HOME` (`haste build` vs `cargo check`) | Linux x86-64 (`rustc 1.99.1`) | 993 ms | 177 ms | 0.2x |
| Empty `HASTE_HOME` (`haste build -o` vs `cargo build`) | Linux x86-64 (`rustc 1.99.1`) | 1.11 s | 424 ms | 0.4x |
| First project build, stdlib indexed (`haste build` vs `cargo check`) | Linux x86-64 (`rustc 1.99.1`) | 122 ms | 177 ms | 1.5x |
| First project build, stdlib indexed (`haste build -o` vs `cargo build`) | Linux x86-64 (`rustc 1.99.1`) | 287 ms | 424 ms | 1.5x |

## Self-host workspace (this repository, macOS ARM64)

`bash scripts/bench.sh all` also checks this repository with `haste build` and `cargo check`. Anyone with a checkout can reproduce it.

| Benchmark | haste | cargo | Speedup |
| --- | ---: | ---: | ---: |
| Cold debug check (`haste build` vs `cargo check`) | 16.16 s (`n=1`) | 20.90 s (`n=1`) | 1.3x |
| Unchanged no-op (`haste build` vs `cargo check`) | 9.6 ms (9.4–20.0) | 74.0 ms (73.6–77.3) | 7.7x |

`haste` checks reached functions for compiler errors only, with no warnings or lints; `cargo check` checks all items and emits warnings.

## `rustc-perf` primary benchmarks (macOS ARM64)

`HASTE_RUSTC_PERF=/path/to/rustc-perf bash scripts/bench.sh rustc-perf` checks all 21 primary crates in [`rust-lang/rustc-perf`](https://github.com/rust-lang/rustc-perf) (`72a235d277d3`) with both `haste build` and `cargo check` (`n=1` per scenario), applying each crate's own `.patch` files for `IncrPatched`. Each crate gets an isolated `HASTE_HOME` with the stdlib pre-indexed (matching `First project build, stdlib indexed` above) and a fresh `cargo` target directory; `cargo-0.87.1`, `image-0.25.6`, and `libc-0.2.172` also failed `cargo check` on `rustc 1.100.1` in this run.

Receipt: [`receipts/bench-rustc-perf/20261130T200858Z-8ff92d0ef7d9`](receipts/bench-rustc-perf/20261130T200858Z-8ff92d0ef7d9) (macOS ARM64, Apple M4, `rustc 1.100.1`, `haste` at `8ff92d0e`; **10 / 21** crates check with both `haste` and `cargo`, plus `libc-0.2.172` checks with `haste` only).

| Benchmark | `haste` Full | `cargo check` Full | `cargo check` IncrFull | `haste` IncrUnchanged | `cargo` IncrUnchanged | `haste` IncrPatched | `haste --daemon` IncrPatched | `cargo` IncrPatched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bitmaps-3.2.1` | 1.28 s | 196 ms | 238 ms | 2.8 ms | 60.5 ms | 519 ms | 50.4 ms | 145 ms |
| `cargo-0.87.1` | fails | fails | fails | fails | fails | fails | fails | fails |
| `clap_derive-4.5.32` | 591 ms | 1.28 s | 1.26 s | 3.1 ms | 60.0 ms | 77.5 ms | 16.8 ms | 171 ms |
| `cranelift-codegen-0.119.0` | fails | 4.47 s | 4.72 s | fails | 74.7 ms | fails | fails | 553 ms |
| `diesel-2.2.10` | fails | 6.09 s | 6.45 s | fails | 70.6 ms | fails | fails | 717 ms |
| `eza-0.21.2` | fails | 7.95 s | 8.05 s | fails | 312 ms | fails | fails | 346 ms |
| `helloworld` | 31.2 ms | 76.4 ms | 77.7 ms | 2.8 ms | 53.5 ms | 24.7 ms | 3.3 ms | 73.6 ms |
| `html5ever-0.31.0` | 1.37 s | 2.13 s | 2.04 s | 3.2 ms | 73.9 ms | 69.1 ms | 14.4 ms | 164 ms |
| `hyper-1.6.0` | fails | 1.79 s | 1.79 s | fails | 71.8 ms | fails | fails | 188 ms |
| `image-0.25.6` | fails | fails | fails | fails | fails | fails | fails | fails |
| `libc-0.2.172` | 540 ms | fails | fails | 5.1 ms | fails | 165 ms | 18.6 ms | fails |
| `nalgebra-0.33.0` | fails | 3.92 s | 4.09 s | fails | 74.3 ms | fails | fails | 510 ms |
| `regex-automata-0.4.8` | fails | 1.13 s | 1.22 s | fails | 62.2 ms | fails | fails | 265 ms |
| `ripgrep-14.1.1` | 794 ms | 1.92 s | 1.97 s | 545 ms | 157 ms | 480 ms | 140 ms | 170 ms |
| `serde-1.0.219` | fails | 938 ms | 1.06 s | fails | 59.0 ms | fails | fails | 311 ms |
| `serde_derive-1.0.219` | 622 ms | 1.28 s | 1.28 s | 3.1 ms | 60.3 ms | 116 ms | 86.7 ms | 318 ms |
| `stm32f4-0.15.1` | 1.85 s | 3.23 s | 3.39 s | 72.6 ms | 102 ms | 519 ms | 266 ms | 650 ms |
| `syn-2.0.101` | 607 ms | 893 ms | 901 ms | 4.1 ms | 75.4 ms | 71.8 ms | 11.8 ms | 216 ms |
| `tokio-1.53.1` | 1.27 s | 3.05 s | 3.10 s | 9.0 ms | 75.1 ms | 622 ms | 209 ms | 485 ms |
| `typenum-1.18.0` | fails | 560 ms | 622 ms | fails | 1.31 s | fails | fails | 368 ms |
| `unicode-normalization-0.1.24` | 121 ms | 516 ms | 501 ms | 3.1 ms | 57.7 ms | 47.8 ms | 4.8 ms | 128 ms |

## Live hot-reload (`examples/live-server`, macOS ARM64)

Save-to-first-changed-response, median of 5, from the macOS receipt above.

- Body edit in `handle()`: `55.0 ms` (`47.6–58.9 ms`), keeping the same PID and open listener socket.
- Compile error while watching: keeps serving the previous code and recovers in `76.8 ms` (`73.4–77.2 ms`) once fixed.
- Structural edit while watching: keeps serving the previous code and prints a restart-required notice.

## AOT codegen runtime (`haste --release` vs `rustc`, baseline-subtracted median of 5, warmed)

The tables show `net` times: each compiler's warmed empty-main startup baseline (median of 7) is subtracted from the raw time. Every run checks that `haste --release`, `rustc -C opt-level=3 -C target-cpu=native`, and matched-flag `rustc -C opt-level=3 -C target-cpu=native -C panic=abort -C codegen-units=1 -C lto=fat` print the same output. `haste --release` uses host CPU features by default, so both `rustc` builds also use `target-cpu=native`. Ratios below `1.00x` are in bold.

In `--release` AOT builds (`haste --release build -o`), bounds, divide-by-zero, and signed `MIN / -1` division-overflow checks lower to hardware traps unless `catch_unwind`, `std::panic::{set_hook, update_hook}`, or `std::thread::{spawn, spawn_unchecked, spawn_scoped, scope}` is reached (`haste --release test` and JIT always keep unwinding enabled, and integer `+`/`-`/`*` wrap in `--release`).

### Linux x86-64 (`rustc 1.99.1`, `haste` at `e11c29c7`, receipt [`receipts/bench-compute/20261130T152511Z-e11c29c7d073`](receipts/bench-compute/20261130T152511Z-e11c29c7d073))

| Workload | `haste --release` (net) | `rustc -O3 native` (net) | `haste / -O3` (`<1.00x` = faster) | `rustc` matched (net) | `haste / matched` (`<1.00x` = faster) | Output |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `sha256` (2M blocks) | 216 ms | 239 ms | **0.90x** | 277 ms | **0.78x** | exact match (`2980548810864065682`) |
| `sieve` (20x 4M primes) | 44.4 ms | 50.0 ms | **0.89x** | 49.7 ms | **0.89x** | exact match (`10840522878760`) |
| `sort` (8x 500k quicksort + bsearch) | 183 ms | 178 ms | 1.03x | 177 ms | 1.03x | exact match (`1823227901928002215`) |
| `scan` (1200x JSON byte scanner) | 74.1 ms | 74.0 ms | 1.00x | 74.1 ms | 1.00x | exact match (`2400205310288`) |
| `fp_iter` (4096x f64 generic iterator) | 154 ms | 153 ms | 1.01x | 252 ms | **0.61x*** | exact match (`4733336957083238967`) |

*\* On this host the matched `rustc` build of `fp_iter` is slower than plain `-O3` (`252` vs `153 ms`). Compare against the `-O3` column for this workload.*

### macOS ARM64 (`rustc 1.98.1`, `haste` at `147bd901`, receipt [`receipts/bench-all/20261130T150826Z-147bd901311b`](receipts/bench-all/20261130T150826Z-147bd901311b))

| Workload | `haste --release` (net) | `rustc -O3 native` (net) | `haste / -O3` (`<1.00x` = faster) | `rustc` matched (net) | `haste / matched` (`<1.00x` = faster) | Output |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `sha256` (2M blocks) | 277 ms | 285 ms | **0.97x** | 285 ms | **0.97x** | exact match (`2980548810864065682`) |
| `sieve` (20x 4M primes) | 59.8 ms | 79.0 ms | **0.76x** | 78.5 ms | **0.76x** | exact match (`10840522878760`) |
| `sort` (8x 500k quicksort + bsearch) | 178 ms | 178 ms | 1.00x | 173 ms | 1.02x | exact match (`1823227901928002215`) |
| `scan` (1200x JSON byte scanner) | 99.5 ms | 98.1 ms | 1.01x | 99.6 ms | 1.00x | exact match (`2400205310288`) |
| `fp_iter` (4096x f64 generic iterator) | 132 ms | 159 ms | **0.83x** | 160 ms | **0.83x** | exact match (`4733336957083238967`) |

## Upstream `rust-lang/rust` UI suite (`scripts/rustc-ui.sh`, macOS ARM64)

Measured on 2026-11-30 with `haste` at `147bd901` against `rust-lang/rust` `tests/ui` at `db3dbc6271ae`, in JIT mode (`--aot` off), with compiletest's default edition (2015) unless a test sets `//@ edition`. Receipt: [`receipts/ui/20261130T150256Z-147bd901311b`](receipts/ui/20261130T150256Z-147bd901311b). The upstream suite changes daily, so counts from another revision are not directly comparable. Every count below uses all tests of its kind as the denominator; skipped tests count as not passed.

| Suite | Tests | Passed | Share of all tests | Share of tests without `#![feature]` |
| --- | ---: | ---: | ---: | ---: |
| Pass tests (`run-pass`, `check-pass`, `build-pass`, or `fn main` with no error annotation) | 8,019 | **3,870** | **48.3%** | 62.7% (of 6,177) |
| Borrowck error tests (`tests/ui/borrowck` files with an expected `//~ ERROR`) | 403 | **218** | **54.1%** | 56.8% (of 384) |

A pass test passes when `haste` compiles it with no error and, for run-pass, the JIT run exits with the same status and prints the same stdout as the `rustc` build. A borrowck test passes only when `haste` reports borrow errors on exactly the lines that carry an expected `//~ ERROR` annotation.

Why tests did not run:

| Reason | Pass tests | Borrowck tests |
| --- | ---: | ---: |
| Needs a nightly `#![feature]` | 1,842 | 19 |
| Needs an auxiliary crate (`aux-build`) | 486 | 0 |
| Needs `compile-flags` | 709 | 4 |
| Per-revision directives (`//@[rev] ...`); plain `revisions` run once per revision with `--cfg` | 265 | 20 |
| Platform `only-`/`ignore-` | 111 | 1 |
| Other (external `extern crate`, stock `rustc` fails it or accepts a borrowck test, or nondeterministic output) | 350 | 1 |

Of the tests that ran, `haste` passes `3,870 / 4,256` pass tests (run-pass `2,131 / 2,334` with `68` crashes, check/build-pass `1,739 / 1,922` with `2` crashes). It passes `218 / 358` borrowck tests (`4` crashes); `310 / 358` get a borrow error (`92` on a different line or missing a line), while `28` upstream borrowck error tests are still silently accepted (see `failures.tsv` in the receipt).

## Crate compatibility

`scripts/probes.sh` cross-checks the probes under `tests/probes/` against `rustc` in both JIT and `--release` AOT modes (`tests/probes/so` is JIT-only). Note that probes exercise these crates as **dependencies** (where `haste` checks reached paths lazily); full crate-wide checks of upstream crates themselves are tracked in the `rustc-perf` table above (where `serde-1.0.219` and `regex-automata-0.4.8` currently fail). The bundled `tests/probes/` suite covers `serde`/`serde_json`, `clap`, `regex`, `toml`, `winnow`, multi-crate workspaces, and local proc-macros (`tests/probes/pc`), while `rusqlite`, `#[tokio::test]`, `prost`, `uuid`, and `chrono` were verified in external test crates rather than bundled in `tests/probes/`:

| Crate or workload | Status | Notes |
| --- | --- | --- |
| Pure-Rust multi-crate workspaces (`[workspace.dependencies]`, path crates) | Supported (JIT + AOT) | `tests/probes/ws` |
| `serde` (`derive`) + `serde_json` (`raw_value`), `toml` (`0.8`) | Supported (JIT + AOT) | `tests/probes/sj`, `tests/probes/fp`, `tests/probes/ws` |
| `clap` (`4.x`, `derive`), `regex` (`1.x`), `winnow` (`0.7`) | Supported (JIT + AOT) | `tests/probes/cd`, `tests/probes/rx`, `tests/probes/wn` |
| `#[tokio::test]` (`current_thread`, `multi_thread`, `LocalSet`, `start_paused`) | Supported (JIT) | Verified in external 9-test Tokio suite (not bundled in `tests/probes/`); `harness = false` unsupported |
| Procedural macros (`derive`, attribute, function-like) | Supported (JIT + AOT) | `tests/proc-macro`, `tests/probes/pc` |
| `rusqlite` (`0.32`, `bundled` C `libsqlite3.a`) | Supported (JIT + host-local Unix AOT) | Verified in external test crate (not bundled in `tests/probes/`); links cached `$HASTE_HOME/native/*.so` shared helper via `CC -shared` |
| `prost` (`0.13`), `uuid` (`1.x`), `chrono` (`0.4`) | Supported (JIT + AOT) | Verified in external test crates (not bundled in `tests/probes/`) |
| Crates bundling static C archives (`lib*.a`, e.g. `rusqlite` `bundled`, `tikv-jemalloc-sys`) | JIT + host-local Unix AOT (`build -o`); cross-target AOT errors | Host-local `$HASTE_HOME/native/` shared helper (not standalone); see [README.md#limits](README.md#limits) |
| `reqwest` / `openssl-sys` | Untested | Not covered in `tests/probes` |
| Nightly `#![feature(...)]` crates | Unsupported | Stable syntax and stdlib only |

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `HASTE_HOME` | `$XDG_CACHE_HOME/haste`, else `~/.cache/haste` (`%LOCALAPPDATA%\haste` on Windows) | Cache directory for stdlib index, substrates, native helpers, `build.rs` outputs, and daemon registry. |
| `HASTE_LIBRARY` | Active `rustc --print sysroot` `rust-src` library, else newest `rustup` toolchain with `rust-src` | Explicit path to the Rust standard library `library/` directory. |
| `HASTE_NO_DAEMON` | Unset (`0`) | Set to `1` to bypass running `haste serve` daemons. |
| `HASTE_SERVE_IDLE_SECS` | `900` (`--daemon`); unset (`haste serve`) | Idle timeout in seconds for `--daemon` workers; foreground `haste serve` runs until stopped unless set. |
| `HASTE_NO_NOOP` | Unset (`0`) | Set to `1` to disable the unchanged-workspace skip check on one-shot `haste build`. |
| `HASTE_X64_BASELINE` | Unset (`0`) | Set to `1` on x86-64 to disable host CPU feature detection beyond baseline SSE2. |
| `HASTE_FN_ALIGN` | `16` (loop-free) / `64` (with loops) | Uniform function alignment override in bytes (power of two, `>= 16`) for AOT binaries. |
| `HASTE_DEBUG_INFO` | Enabled in debug builds | Set to `1` to emit DWARF `.debug_line` in `--release` Linux ELF binaries, or `0` to disable in debug builds. |
| `HASTE_SYMBOLS` | Enabled when debug info is on | Set to `1` to keep the symbol table in `--release` AOT binaries without `.debug_line`, or `0` to strip it. |

See [ARCHITECTURE.md](ARCHITECTURE.md#internal-debugging-and-tuning-variables) for compiler-internal trace, verification, and stencil tuning variables.

## Verify it yourself

To build from a local checkout and run the verification suites:

```bash
cargo build --release -p haste
./target/release/haste --version
./target/release/haste run examples/hello -- --your-arg

cargo test --locked -p haste-codegen                                                 # codegen unit tests
cargo test --locked -p haste --lib                                                   # compiler unit tests
cargo test --locked -p haste --test compiler_api --test soundness --test regressions # integration & soundness tests
bash scripts/check.sh                                                                # JIT + AOT differential suite vs rustc
bash scripts/check.sh tests/async                                                    # async differential suite vs rustc
bash scripts/check.sh tests/proc-macro                                               # proc-macro differential suite vs rustc
bash scripts/probes.sh                                                               # real-world crate probes vs rustc
bash scripts/bench.sh                                                                # build-speed and AOT runtime benchmarks
bash scripts/rustc-ui.sh                                                             # upstream rust-lang/rust tests/ui/ suite
```
