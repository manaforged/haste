haste 147bd901311b (dirty=0) | Darwin arm64, Apple M4 | rustc 1.98.1 (48a229cea 2026-09-01)


### Build Speed (`tests/diff`, 144 cases, median (min–max) of 5 edits / 5 no-ops)

| Benchmark | haste | cargo | Speedup |
| --- | ---: | ---: | ---: |
| Single-line edit (`haste build --daemon` vs `cargo check`) | 7.1 ms (6.4 ms–7.8 ms) | 140 ms (139 ms–141 ms) | 19.8x |
| Single-line edit (`haste build` vs `cargo check`) | 78.4 ms (65.0 ms–82.9 ms) | 141 ms (140 ms–147 ms) | 1.8x |
| Single-line edit (`haste build -o` vs `cargo build`) | 141 ms (140 ms–197 ms) | 273 ms (270 ms–292 ms) | 1.9x |
| Unchanged no-op (`haste build` vs `cargo check`) | 2.6 ms (2.5 ms–3.2 ms) | 81.9 ms (81.3 ms–84.0 ms) | 31.3x |
| Unchanged no-op (`haste build -o` vs `cargo build`) | 2.8 ms (2.8 ms–3.2 ms) | 82.0 ms (81.8 ms–82.6 ms) | 29.5x |
| Empty HASTE_HOME (`haste build` vs `cargo check`) | 619 ms (n=1) | 247 ms (n=1) | 0.4x |
| Empty HASTE_HOME (`haste build -o` vs `cargo build`) | 804 ms (n=1) | 562 ms (n=1) | 0.7x |
| First project build, stdlib indexed (`haste build` vs `cargo check`) | 77.2 ms (n=1) | 247 ms (n=1) | 3.2x |
| First project build, stdlib indexed (`haste build -o` vs `cargo build`) | 255 ms (n=1) | 562 ms (n=1) | 2.2x |

### Self-Host Check Speed (`.`)

| Benchmark | haste | cargo | Speedup |
| --- | ---: | ---: | ---: |
| Cold debug (`haste build` vs `cargo check`) | 16.16 s (n=1) | 20.90 s (n=1) | 1.3x |
| Unchanged no-op (`haste build` vs `cargo check`) | 9.6 ms (9.4 ms–20.0 ms) | 74.0 ms (73.6 ms–77.3 ms) | 7.7x |

`rustc` flags: `--edition=2021 -C opt-level=3 -C target-cpu=native`; matched adds `-C panic=abort -C codegen-units=1 -C lto=fat`. `haste --release` uses host CPU features by default, so both `rustc` builds use `target-cpu=native`.
Empty-main startup baseline (median of 7, warmed): h = 2.2 ms | c = 4.5 ms | m = 4.7 ms

### AOT Codegen Runtime (net = raw − empty-main baseline, median (min–max) of 5, warmed, scale=default)

| Workload | haste --release net | rustc -O3 native net | haste / -O3 | rustc matched net | haste / matched | raw median h / c / m | Output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sha256` | 277 ms (277 ms–278 ms) | 285 ms (285 ms–285 ms) | 0.97x | 285 ms (285 ms–285 ms) | 0.97x | 279 ms / 289 ms / 289 ms | exact match (`2980548810864065682`) |
| `sieve` | 59.8 ms (59.6 ms–60.9 ms) | 79.0 ms (78.4 ms–79.1 ms) | 0.76x | 78.5 ms (78.1 ms–78.8 ms) | 0.76x | 61.9 ms / 83.5 ms / 83.2 ms | exact match (`10840522878760`) |
| `sort` | 178 ms (178 ms–178 ms) | 178 ms (178 ms–179 ms) | 1.00x | 173 ms (172 ms–174 ms) | 1.02x | 180 ms / 183 ms / 178 ms | exact match (`1823227901928002215`) |
| `scan` | 99.5 ms (97.5 ms–101 ms) | 98.1 ms (96.0 ms–102 ms) | 1.01x | 99.6 ms (94.6 ms–106 ms) | 1.00x | 102 ms / 103 ms / 104 ms | exact match (`2400205310288`) |
| `fp_iter` | 132 ms (132 ms–133 ms) | 159 ms (159 ms–159 ms) | 0.83x | 160 ms (160 ms–160 ms) | 0.83x | 135 ms / 164 ms / 165 ms | exact match (`4733336957083238967`) |

### Live hot-reload (`examples/live-server`, save-to-first-changed-response, median (min–max) of 5)

| Benchmark | haste run --watch | Same PID |
| --- | ---: | ---: |
| Body edit in `handle()` | 55.0 ms (47.6 ms–58.9 ms) | yes |
| Compile error, then fix | 76.8 ms (73.4 ms–77.2 ms) | yes |
