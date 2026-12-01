haste 147bd901311b (dirty=0) | Darwin arm64, Apple M4 | rustc 1.98.1 (48a229cea 2026-09-01)

Default edition: 2015 (compiletest RUSTC_DEFAULT unless HASTE_UI_EDITION)

| Suite | Total | Skipped | Ran | Passed | Lax | OtherErr | Failed | Crashed | Pass Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| borrowck | 403 | 45 | 358 | 218 | 310 | 16 | 120 | 4 | 60.9% |
| pass (all) | 8019 | 3763 | 4256 | 3870 | - | 0 | 316 | 70 | 90.9% |
|   run-pass | - | - | 2334 | 2131 | - | 0 | 135 | 68 | 91.3% |
|   check/build-pass | - | - | 1922 | 1739 | - | 0 | 181 | 2 | 90.5% |
| **total** | **8422** | **3808** | **4614** | **4088** | - | **16** | **436** | **74** | **88.6%** |

### Suite Breakdown

- `borrowck`: total=403 skipped=45 (feature=19 aux-build=0 compile-flags=4 revisions=20 only/ignore=1 other=1) ran=358 passed=218 lax=310 other-err=16 failed=120 crashed=4
- `borrowck` coverage: passed 218 of 403 tests (54.1%); 218 of 384 tests without `#![feature]` (56.8%)
- `pass`: total=8019 skipped=3763 (feature=1842 aux-build=486 compile-flags=709 revisions=265 only/ignore=111 other=350) ran=4256 passed=3870 failed=316 crashed=70 (run-pass: ran=2334 passed=2131 failed=135 crashed=68; check/build-pass: ran=1922 passed=1739 failed=181 crashed=2)
- `pass` coverage: passed 3870 of 8019 tests (48.3%); 3870 of 6177 tests without `#![feature]` (62.7%)

Borrowck accuracy: strict=218/358 (60.9%) lax=310/358 (86.6%)

Pass accuracy (jit): run-pass=2131/2334 (91.3%) check/build-pass=1739/1922 (90.5%)

### Top 10 Failing Tests

- `[borrowck]` `borrowck/accidentally-cloning-ref-borrow-error.rs` — other-err: error[type]: mismatched types: `&mut &X<Y>` and `&mut X<Var(4)>`
- `[borrowck]` `borrowck/alias-liveness/escaping-bounds-2.rs` — accepted
- `[borrowck]` `borrowck/alias-liveness/name-region.rs` — accepted
- `[borrowck]` `borrowck/already-borrowed-as-mutable-if-let-133941.rs` — borrow diagnostic on other lines than //~ ERROR 24,29,33,37,40,43
- `[borrowck]` `borrowck/argument_number_mismatch_ice.rs` — other-err: error[type]: method `example` has an incompatible type for trait
- `[borrowck]` `borrowck/array-slice-coercion-mismatch-15783.rs` — other-err: error[type]: mismatched types: `Option<&[&str; 1]>` and `Option<&[&str]>`
- `[borrowck]` `borrowck/assign-op-invariance-lifetime.rs` — borrow diagnostic on other lines than //~ ERROR 35
- `[borrowck]` `borrowck/assignment-to-immutable-ref.rs` — borrow diagnostic on other lines than //~ ERROR 8,12
- `[borrowck]` `borrowck/augmented-assignments.rs` — borrow diagnostic on other lines than //~ ERROR 20,27
- `[borrowck]` `borrowck/bad-drop-side-effects.rs` — other-err: error: $TMP/borrowck/work/13/crate/src/main.rs:16 h: 

Receipt: receipts/ui/20261130T150256Z-147bd901311b
