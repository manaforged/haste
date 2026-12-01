haste e11c29c7d073 (dirty=0) | Linux x86_64, AMD Ryzen 9 9950X3D 16-Core Processor | rustc 1.99.1 (58cf8f9c3 2026-10-13)


`rustc` flags: `--edition=2021 -C opt-level=3 -C target-cpu=native`; matched adds `-C panic=abort -C codegen-units=1 -C lto=fat`. `haste --release` uses host CPU features by default, so both `rustc` builds use `target-cpu=native`.
Empty-main startup baseline (median of 7, warmed): h = 0.2 ms | c = 0.2 ms | m = 0.2 ms

### AOT Codegen Runtime (net = raw − empty-main baseline, median (min–max) of 5, warmed, scale=default)

| Workload | haste --release net | rustc -O3 native net | haste / -O3 | rustc matched net | haste / matched | raw median h / c / m | Output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sha256` | 216 ms (215 ms–218 ms) | 239 ms (237 ms–242 ms) | 0.90x | 277 ms (275 ms–281 ms) | 0.78x | 216 ms / 239 ms / 277 ms | exact match (`2980548810864065682`) |
| `sieve` | 44.4 ms (44.1 ms–44.8 ms) | 50.0 ms (49.1 ms–50.3 ms) | 0.89x | 49.7 ms (48.8 ms–50.6 ms) | 0.89x | 44.6 ms / 50.2 ms / 49.9 ms | exact match (`10840522878760`) |
| `sort` | 183 ms (182 ms–183 ms) | 178 ms (177 ms–182 ms) | 1.03x | 177 ms (175 ms–179 ms) | 1.03x | 183 ms / 178 ms / 178 ms | exact match (`1823227901928002215`) |
| `scan` | 74.1 ms (71.7 ms–75.2 ms) | 74.0 ms (72.0 ms–75.7 ms) | 1.00x | 74.1 ms (72.2 ms–77.4 ms) | 1.00x | 74.3 ms / 74.2 ms / 74.3 ms | exact match (`2400205310288`) |
| `fp_iter` | 154 ms (153 ms–156 ms) | 153 ms (152 ms–155 ms) | 1.01x | 252 ms (252 ms–255 ms) | 0.61x | 154 ms / 153 ms / 252 ms | exact match (`4733336957083238967`) |
