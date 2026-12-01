haste 8ff92d0ef7d9 (dirty=0) | Darwin arm64, Apple M4 | rustc 1.100.1 (20ddd0171 2026-11-25)


### rustc-perf primary benchmarks (`rust-lang/rustc-perf` at `72a235d277d3`, Check profile, one end-to-end wall-time run per scenario; 10 / 21 crates check with haste)

| Benchmark | haste Full | cargo check Full | cargo check IncrFull | haste IncrUnchanged | cargo IncrUnchanged | haste IncrPatched | haste --daemon IncrPatched | cargo IncrPatched |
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
