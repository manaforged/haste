haste e11c29c7d073 (dirty=0) | Linux x86_64, AMD Ryzen 9 9950X3D 16-Core Processor | rustc 1.99.1 (58cf8f9c3 2026-10-13)


### Build Speed (`tests/diff`, 144 cases, median (min–max) of 5 edits / 5 no-ops)

| Benchmark | haste | cargo | Speedup |
| --- | ---: | ---: | ---: |
| Single-line edit (`haste build --daemon` vs `cargo check`) | 6.0 ms (4.9 ms–6.5 ms) | 76.6 ms (74.1 ms–77.4 ms) | 12.7x |
| Single-line edit (`haste build` vs `cargo check`) | 105 ms (101 ms–107 ms) | 80.2 ms (76.3 ms–85.0 ms) | 0.8x |
| Single-line edit (`haste build -o` vs `cargo build`) | 192 ms (192 ms–217 ms) | 139 ms (134 ms–141 ms) | 0.7x |
| Unchanged no-op (`haste build` vs `cargo check`) | 0.6 ms (0.5 ms–0.9 ms) | 30.3 ms (29.6 ms–32.1 ms) | 52.1x |
| Unchanged no-op (`haste build -o` vs `cargo build`) | 0.9 ms (0.9 ms–1.3 ms) | 29.7 ms (29.1 ms–30.2 ms) | 31.7x |
| Empty HASTE_HOME (`haste build` vs `cargo check`) | 993 ms (n=1) | 177 ms (n=1) | 0.2x |
| Empty HASTE_HOME (`haste build -o` vs `cargo build`) | 1.11 s (n=1) | 424 ms (n=1) | 0.4x |
| First project build, stdlib indexed (`haste build` vs `cargo check`) | 122 ms (n=1) | 177 ms (n=1) | 1.5x |
| First project build, stdlib indexed (`haste build -o` vs `cargo build`) | 287 ms (n=1) | 424 ms (n=1) | 1.5x |
