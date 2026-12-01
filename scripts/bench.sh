#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cargo.sh

usage="usage: $0 [all|compute|build|self|live|workspace|rustc-perf] [--long] | $0 receipt KIND [KEY=VALUE...]"
haste_bin="${HASTE_BIN:-${CARGO_TARGET_DIR:-target}/release/haste}"

receipt_open() {
    local kind=$1 sha dirty cpu dir kv
    shift
    sha=$(git rev-parse HEAD 2>/dev/null || echo unknown)
    dirty=$([ -z "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && echo 0 || echo 1)
    cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || awk -F': ' '/^model name/ { print $2; exit }' /proc/cpuinfo 2>/dev/null || true)
    dir="${HASTE_RECEIPTS:-receipts}/$kind/$(date -u +%Y%m%dT%H%M%SZ)-${sha:0:12}"
    mkdir -p "$dir"
    {
        printf '%s\t%s\n' haste_commit "$sha" haste_dirty "$dirty" \
            haste_version "$("$haste_bin" --version 2>/dev/null || echo unknown)" \
            os "$(uname -s)" arch "$(uname -m)" cpu "${cpu:-unknown}" cpus "$(cpu_count)" \
            rustc "$(rustc --version)" date_utc "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        for kv in "$@"; do printf '%s\t%s\n' "${kv%%=*}" "${kv#*=}"; done
    } >"$dir/meta.tsv"
    printf 'haste %s (dirty=%s) | %s %s, %s | %s\n\n' "${sha:0:12}" "$dirty" "$(uname -s)" "$(uname -m)" "${cpu:-unknown}" "$(rustc --version)" >"$dir/header.md"
    printf '%s\n' "$dir"
}

if [ "${1:-}" = "receipt" ]; then
    [ "$#" -ge 2 ] || { echo "$usage" >&2; exit 2; }
    shift
    receipt_open "$@"
    exit 0
fi

suite="${HASTE_BENCH_SUITE:-all}"
bench_long="${HASTE_BENCH_LONG:-0}"
while [ "$#" -gt 0 ]; do
    case "$1" in
        all|compute|build|self|live|workspace|rustc-perf) suite="$1"; shift ;;
        --long) bench_long=1; shift ;;
        -h|--help)
            echo "$usage"
            exit 0
            ;;
        *)
            echo "$usage" >&2
            exit 2
            ;;
    esac
done

build_haste </dev/null >/dev/null 2>&1 || { echo "haste does not build"; exit 2; }
haste_bin="${HASTE_BIN:-$haste_bin}"
cache_dir="${CARGO_TARGET_DIR:-target}/bench-cache"

tmp=$(mktemp -d)
cargo_tmp="${CARGO_TARGET_DIR:-target}/bench-tmp-$$"
mkdir -p "$cargo_tmp"
trap 'rm -rf "$tmp" "$cargo_tmp"' EXIT

receipt_dir=$(receipt_open "bench-$suite" "suite=$suite" "rounds=${HASTE_BENCH_ROUNDS:-5}" \
    "cold=${HASTE_BENCH_COLD:-1}" "long=$bench_long" "compute_target_cpu=native" \
    "workspace=${HASTE_BENCH_WORKSPACE:+private}")

if [ "$suite" = "all" ] || [ "$suite" = "build" ]; then
    cp -R examples/hello "$cargo_tmp/hello"
    mkdir -p "$cargo_tmp/diff"
    cp tests/diff/Cargo.toml tests/diff/Cargo.lock "$cargo_tmp/diff/"
    cp -R tests/diff/src "$cargo_tmp/diff/src"
    cp tests/case_inputs.rs "$cargo_tmp/case_inputs.rs"
fi

if [ "$suite" = "all" ] || [ "$suite" = "live" ]; then
    cp -R examples/live-server "$cargo_tmp/live"
    rm -rf "$cargo_tmp/live/target"
fi

if [ "$suite" = "all" ] || [ "$suite" = "compute" ]; then
    mkdir -p "$tmp/empty/src"
    cat > "$tmp/empty/Cargo.toml" <<'EOF'
[package]
name = "empty"
version = "0.1.0"
edition = "2021"
EOF
    cat > "$tmp/empty/Cargo.lock" <<'EOF'
version = 4

[[package]]
name = "empty"
version = "0.1.0"
EOF
    cat > "$tmp/empty/src/main.rs" <<'EOF'
fn main() {}
EOF
    mkdir -p "$tmp/compute/src"
    cat > "$tmp/compute/Cargo.toml" <<'EOF'
[package]
name = "compute"
version = "0.1.0"
edition = "2021"
EOF
    cat > "$tmp/compute/Cargo.lock" <<'EOF'
version = 4

[[package]]
name = "compute"
version = "0.1.0"
EOF
    cat > "$tmp/compute/src/main.rs" <<'EOF'
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let j = i * 4;
        w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g; g = f; f = e; e = d.wrapping_add(t1);
        d = c; c = b; b = a; a = t1.wrapping_add(t2);
    }
    state[0] = state[0].wrapping_add(a); state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c); state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e); state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g); state[7] = state[7].wrapping_add(h);
}

fn bench_sha256(mult: usize) -> u64 {
    let mut state = [0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut block = [0u8; 64];
    for i in 0..64 { block[i] = (i as u8).wrapping_mul(37).wrapping_add(13); }
    for round in 0..(2_000_000usize * mult) {
        block[0] = round as u8;
        block[1] = (round >> 8) as u8;
        block[2] = (round >> 16) as u8;
        block[3] = (round >> 24) as u8;
        sha256_compress(&mut state, &block);
    }
    u64::from(state[0]) << 32 | u64::from(state[7])
}

fn bench_sieve(mult: usize) -> u64 {
    const N: usize = 4_000_000;
    let mut is_prime = vec![1u8; N + 1];
    let mut total = 0u64;
    for round in 0..(20 * mult) {
        let n = std::hint::black_box(N - (round % 1000) * 1021);
        is_prime[..=n].fill(1);
        is_prime[0] = 0;
        is_prime[1] = 0;
        let mut p = 2;
        while p * p <= n {
            if is_prime[p] != 0 {
                let mut m = p * p;
                while m <= n {
                    is_prime[m] = 0;
                    m += p;
                }
            }
            p += 1;
        }
        let mut sum = 0u64;
        for (i, &flag) in is_prime[..=n].iter().enumerate() {
            if flag != 0 { sum = sum.wrapping_add(i as u64); }
        }
        total = total.wrapping_add(sum);
    }
    total
}

fn quicksort(a: &mut [u64]) {
    if a.len() <= 16 {
        for i in 1..a.len() {
            let x = a[i];
            let mut j = i;
            while j > 0 && a[j - 1] > x {
                a[j] = a[j - 1];
                j -= 1;
            }
            a[j] = x;
        }
        return;
    }
    let mid = a.len() / 2;
    let pivot = a[mid];
    let (mut i, mut j) = (0usize, a.len() - 1);
    loop {
        while a[i] < pivot { i += 1; }
        while a[j] > pivot { j -= 1; }
        if i >= j { break; }
        a.swap(i, j);
        i += 1;
        j -= 1;
    }
    quicksort(&mut a[..=j]);
    quicksort(&mut a[j + 1..]);
}

fn bench_sort(mult: usize) -> u64 {
    let mut data = Vec::with_capacity(500_000);
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut acc = 0u64;
    for _ in 0..(8 * mult) {
        data.clear();
        for _ in 0..500_000 {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            data.push(s);
        }
        quicksort(&mut data);
        for i in (0..data.len()).step_by(97) {
            if let Ok(pos) = data.binary_search(&data[i]) {
                acc = acc.wrapping_add(pos as u64 ^ data[pos]);
            }
        }
    }
    acc
}

fn bench_scan(mult: usize) -> u64 {
    let sample = br#"{"id":12345,"name":"alpha_beta","tags":["rust","compiler","jit","aot"],"active":true,"score":987654}"#;
    let mut buf = Vec::with_capacity(sample.len() * 2000);
    for _ in 0..2000 { buf.extend_from_slice(sample); }
    let mut total = 0u64;
    for round in 0..(1200 * mult) {
        buf[6 + (round % 5)] = b'0' + ((round % 9) as u8) + 1;
        let _ = std::hint::black_box(buf.as_ptr());
        let mut i = 0;
        while i < buf.len() {
            match buf[i] {
                b'{' | b'}' | b'[' | b']' | b':' | b',' => { total += 1; i += 1; }
                b'"' => {
                    i += 1;
                    let start = i;
                    while i < buf.len() && buf[i] != b'"' {
                        if buf[i] == b'\\' { i += 2; } else { i += 1; }
                    }
                    total += (i - start) as u64;
                    i += 1;
                }
                b'0'..=b'9' => {
                    let mut v = 0u64;
                    while i < buf.len() && buf[i].is_ascii_digit() {
                        v = v.wrapping_mul(10).wrapping_add((buf[i] - b'0') as u64);
                        i += 1;
                    }
                    total = total.wrapping_add(v);
                }
                _ => { i += 1; }
            }
        }
    }
    total
}

fn weighted_reduce<I, F>(iter: I, mut f: F) -> f64
where
    I: Iterator<Item = (usize, f64)>,
    F: FnMut(usize, f64) -> f64,
{
    iter.fold(0.0f64, |acc, (idx, v)| acc + f(idx, v))
}

fn bench_fp_iter(mult: usize) -> u64 {
    const N: usize = 65_536;
    let mut xs = Vec::with_capacity(N);
    let mut ys = Vec::with_capacity(N);
    for i in 0..N {
        let t = (i as f64 + 1.0) * 0.000125;
        xs.push(t * 1.125 - 0.5);
        ys.push(1.0 / (1.0 + t * t));
    }
    let mut total = 0.0f64;
    for round in 0..(4096usize * mult) {
        let scale = 1.0 + (round as f64) * 0.015625;
        let zipped = xs
            .iter()
            .zip(ys.iter())
            .enumerate()
            .filter(|(i, _)| (i & 3) != 3)
            .map(|(i, (&a, &b))| (i, (a * b + 0.25) / (1.0 + (a * a))));
        let part = weighted_reduce(zipped, |idx, val| {
            let w = if (idx & 1) == 0 { scale } else { -0.5 * scale };
            val * w
        });
        total += part;
        let slot = (round * 13) % N;
        xs[slot] = xs[slot] * 0.999_938_964_843_75 + 0.000_244_140_625;
    }
    total.to_bits()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let arg = args.next().unwrap_or_else(|| "all".to_owned());
    let mult: usize = args
        .next()
        .and_then(|s| s.parse().ok())
        .filter(|&m| m >= 1)
        .unwrap_or(1);
    let out = match arg.as_str() {
        "sha256" => bench_sha256(mult),
        "sieve" => bench_sieve(mult),
        "sort" => bench_sort(mult),
        "scan" => bench_scan(mult),
        "fp_iter" => bench_fp_iter(mult),
        _ => bench_sha256(mult) ^ bench_sieve(mult) ^ bench_sort(mult) ^ bench_scan(mult) ^ bench_fp_iter(mult),
    };
    println!("{out}");
}
EOF
fi

tee "$receipt_dir/summary.md" <"$receipt_dir/header.md"
python3 - "$tmp" "$haste_bin" "$suite" "$cache_dir" "$cargo_tmp" "$bench_long" "$receipt_dir" <<'PYEOF' | tee -a "$receipt_dir/summary.md"
import atexit
import contextlib
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

tmp, haste_bin, suite, cache_dir, cargo_tmp, long_flag, receipt_dir = sys.argv[1:8]
bench_long = long_flag == "1"
mult = 4 if bench_long else 1
run_cold = os.environ.get("HASTE_BENCH_COLD", "1") != "0"
rounds = max(1, int(os.environ.get("HASTE_BENCH_ROUNDS", "5")))
baseline_rounds = max(rounds, 7)
noop_rounds = 5
daemon_ready_polls = 100
live_start_s, live_edit_s, live_settle_s = 120.0, 30.0, 1.0
workloads = ("sha256", "sieve", "sort", "scan", "fp_iter")
rustc_o3 = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native"]
rustc_variants = {"c": rustc_o3, "m": rustc_o3 + ["-C", "panic=abort", "-C", "codegen-units=1", "-C", "lto=fat"]}
quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
warm_haste_env = dict(os.environ)
cargo_env = {k: v for k, v in os.environ.items() if k not in ("RUSTC_WRAPPER", "CARGO_BUILD_RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER")}
cargo_env["CARGO_BUILD_RUSTC_WRAPPER"] = ""
cargo_env["CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER"] = ""

runs = []

def flush_runs():
    with open(os.path.join(receipt_dir, "runs.tsv"), "w") as fh:
        fh.write("key\trun\tms\n")
        for key, idx, ms in runs:
            fh.write(f"{key}\t{idx}\t{ms:.3f}\n")

atexit.register(flush_runs)

def isolated_haste_env(tag):
    if not run_cold:
        return warm_haste_env
    return {**os.environ, "HASTE_HOME": os.path.join(tmp, f"haste_home_{tag}")}

cargo_bin = "cargo"
try:
    resolved = subprocess.run(["rustup", "which", "cargo"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    if resolved.returncode == 0 and resolved.stdout.strip():
        cargo_bin = resolved.stdout.strip()
except OSError:
    pass

def cargo_cmd(sub, target_dir, manifest=None, *extra):
    cmd = [cargo_bin, sub, "--quiet", "--locked", *extra]
    if manifest is not None:
        cmd.extend(["--manifest-path", manifest])
    cmd.extend(["--target-dir", target_dir])
    return cmd

def timed(key, cmd, env=None, expect=None, timeout=None, capture_err=False):
    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE if capture_err else subprocess.DEVNULL, text=True, check=True, timeout=timeout)
    ms = (time.perf_counter() - t0) * 1000.0
    runs.append((key, sum(1 for k, _, _ in runs if k == key), ms))
    if expect is not None and res.stdout.strip() != expect:
        sys.exit(f"NONDETERMINISTIC output for {cmd}: {expect!r} vs {res.stdout.strip()!r}")
    return ms

def samples(n, key, cmd, env=None):
    return [timed(key, cmd, env=env) for _ in range(n)]

def output_of(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True).stdout.strip()

def fmt_ms(ms):
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f} s"
    if ms >= 100.0:
        return f"{round(ms)} ms"
    return f"{ms:.1f} ms"

def fmt_stat(vals, base=0.0):
    net = [max(0.0, v - base) for v in vals]
    if len(net) == 1:
        return f"{fmt_ms(net[0])} (n=1)"
    return f"{fmt_ms(statistics.median(net))} ({fmt_ms(min(net))}–{fmt_ms(max(net))})"

def ratio(a, b, base_a=0.0, base_b=0.0):
    num = max(0.0, statistics.median(a) - base_a)
    return num / max(statistics.median(b) - base_b, 1e-3)

def print_table(title, header, rows):
    print()
    print(title)
    print()
    print("| " + " | ".join(header) + " |")
    print("| --- |" + " ---: |" * (len(header) - 1))
    for row in rows:
        print("| " + " | ".join(row) + " |")

def build_rows(rows):
    return [(label, fmt_stat(h), fmt_stat(c), f"{ratio(c, h):.1f}x") for label, h, c in rows]

def edit_loop(section, apply_edit, indices, cmds):
    out = {key: [] for key, _, _ in cmds}
    for i in indices:
        apply_edit(i)
        for key, cmd, env in (cmds if i % 2 else cmds[::-1]):
            out[key].append(timed(f"{section}/{key}", cmd, env=env))
    return out

@contextlib.contextmanager
def daemon(section, path, env, args=()):
    stop = lambda: subprocess.run([haste_bin, "serve", "stop", path], env=env, **quiet)
    prev = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    def on_signal(signum, _frame):
        stop()
        sys.exit(128 + signum)
    for s in prev:
        signal.signal(s, on_signal)
    try:
        start = timed(f"{section}/daemon-start", [haste_bin, "build", "--daemon", *args, path], env=env)
        for _ in range(daemon_ready_polls):
            st = subprocess.run([haste_bin, "serve", "status", path], env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            if "pid=" in st.stdout:
                break
            time.sleep(0.1)
        else:
            sys.exit("haste serve daemon did not become ready")
        yield start
    finally:
        stop()
        for s, handler in prev.items():
            signal.signal(s, handler)

def bench_build():
    hello_dir = os.path.join(cargo_tmp, "hello")
    diff_dir = os.path.join(cargo_tmp, "diff")
    diff_manifest = os.path.join(diff_dir, "Cargo.toml")
    diff_main = Path(diff_dir) / "src" / "main.rs"
    case_count = sum(len(re.findall(r'"case_[a-zA-Z0-9_]+"', p.read_text())) for p in (Path(diff_dir) / "src").glob("*.rs"))
    cargo_build_target = os.path.join(cargo_tmp, "cargo_build_target")
    haste_out_bin = os.path.join(cargo_tmp, "diff_haste_out")
    check_env, emit_env, daemon_env = (isolated_haste_env(t) for t in ("check", "emit", "daemon"))
    cmds = {
        "haste-check": ([haste_bin, "build", diff_dir], check_env),
        "cargo-check": (cargo_cmd("check", os.path.join(cargo_tmp, "cargo_check_target"), diff_manifest), cargo_env),
        "haste-emit": ([haste_bin, "build", "-o", haste_out_bin, diff_dir], emit_env),
        "cargo-build": (cargo_cmd("build", cargo_build_target, diff_manifest), cargo_env),
    }
    empty = {}
    if run_cold:
        for key in ("haste-check", "haste-emit"):
            empty[key] = [timed(f"diff/empty/{key}", cmds[key][0], env=isolated_haste_env(f"empty_{key}"))]
        for env in (check_env, emit_env, daemon_env):
            subprocess.run([haste_bin, "build", hello_dir], env=env, check=True, **quiet)
    first = {key: [timed(f"diff/first/{key}", cmd, env=env)] for key, (cmd, env) in cmds.items()}
    noop = {key: samples(noop_rounds, f"diff/noop/{key}", cmd, env) for key, (cmd, env) in cmds.items()}

    orig_src = diff_main.read_text()
    needle = "(x + 3)"
    assert needle in orig_src, f"expected {needle!r} in {diff_main}"
    seed = int(time.time()) % 100_000
    def apply_edit(i):
        new_src = orig_src.replace(needle, f"(x + {seed + i * 10})", 1)
        assert new_src != orig_src, f"failed to mutate {diff_main}"
        diff_main.write_text(new_src)
    cargo_out_bin = os.path.join(cargo_build_target, "debug", "diff" + (".exe" if os.name == "nt" else ""))
    prev_out = [subprocess.check_output([haste_out_bin], stderr=subprocess.DEVNULL)]
    def apply_checked(i):
        if i > 1:
            h_out = subprocess.check_output([haste_out_bin], stderr=subprocess.DEVNULL)
            assert h_out == subprocess.check_output([cargo_out_bin], stderr=subprocess.DEVNULL), f"edit {i - 1}: haste output differed from cargo output"
            assert h_out != prev_out[0], f"edit {i - 1}: rebuilt executable output did not change"
            prev_out[0] = h_out
        if i <= rounds:
            apply_edit(i)
    edits = edit_loop("diff/edit", apply_checked, range(1, rounds + 1), [(k, *cmds[k]) for k in cmds])
    apply_checked(rounds + 1)
    rows = []
    if os.name == "posix":
        with daemon("diff", diff_dir, daemon_env):
            d = edit_loop("diff/daemon-edit", apply_edit, range(rounds + 1, 2 * rounds + 1),
                          [("haste-daemon", [haste_bin, "build", "--daemon", diff_dir], daemon_env), ("cargo-check", *cmds["cargo-check"])])
        rows.append(("Single-line edit (`haste build --daemon` vs `cargo check`)", d["haste-daemon"], d["cargo-check"]))
    rows += [
        ("Single-line edit (`haste build` vs `cargo check`)", edits["haste-check"], edits["cargo-check"]),
        ("Single-line edit (`haste build -o` vs `cargo build`)", edits["haste-emit"], edits["cargo-build"]),
        ("Unchanged no-op (`haste build` vs `cargo check`)", noop["haste-check"], noop["cargo-check"]),
        ("Unchanged no-op (`haste build -o` vs `cargo build`)", noop["haste-emit"], noop["cargo-build"]),
    ]
    first_label = "First project build, stdlib indexed" if run_cold else "Warm cache"
    if run_cold:
        rows += [
            ("Empty HASTE_HOME (`haste build` vs `cargo check`)", empty["haste-check"], first["cargo-check"]),
            ("Empty HASTE_HOME (`haste build -o` vs `cargo build`)", empty["haste-emit"], first["cargo-build"]),
        ]
    rows += [
        (f"{first_label} (`haste build` vs `cargo check`)", first["haste-check"], first["cargo-check"]),
        (f"{first_label} (`haste build -o` vs `cargo build`)", first["haste-emit"], first["cargo-build"]),
    ]
    print_table(f"### Build Speed (`tests/diff`, {case_count} cases, median (min–max) of {rounds} edits / {noop_rounds} no-ops)",
                ["Benchmark", "haste", "cargo", "Speedup"], build_rows(rows))

def bench_self():
    haste_cmd = [haste_bin, "build", "."]
    rows = []
    if run_cold:
        env = isolated_haste_env("self")
        cargo_check = cargo_cmd("check", os.path.join(cargo_tmp, "self_cargo_check_target"))
        rows.append(("Cold debug (`haste build` vs `cargo check`)", [timed("self/cold/haste", haste_cmd, env=env)], [timed("self/cold/cargo", cargo_check, env=cargo_env)]))
    else:
        env = warm_haste_env
        target = os.path.join(cache_dir, "self_cargo_check")
        os.makedirs(target, exist_ok=True)
        cargo_check = cargo_cmd("check", target)
        procs = [subprocess.Popen(haste_cmd, env=env, **quiet), subprocess.Popen(cargo_check, env=cargo_env, **quiet)]
        if any(p.wait() != 0 for p in procs):
            sys.exit(1)
    rows.append(("Unchanged no-op (`haste build` vs `cargo check`)", samples(noop_rounds, "self/noop/haste", haste_cmd, env), samples(noop_rounds, "self/noop/cargo", cargo_check, cargo_env)))
    print_table("### Self-Host Check Speed (`.`)", ["Benchmark", "haste", "cargo", "Speedup"], build_rows(rows))

def bench_workspace(root):
    leaf = Path(root) / os.environ["HASTE_BENCH_LEAF"]
    public = Path(root) / os.environ["HASTE_BENCH_PUBLIC"]
    originals = {leaf: leaf.read_text(), public: public.read_text()}
    oneshot_env, daemon_env = isolated_haste_env("ws_oneshot"), isolated_haste_env("ws_daemon")
    cargo_check = ("cargo-check", cargo_cmd("check", os.path.join(cargo_tmp, "ws_cargo_target"), os.path.join(root, "Cargo.toml"), "--workspace"), cargo_env)
    edits = {
        "leaf": (leaf, lambda i: f"\n#[allow(dead_code)]\nfn haste_bench_edit() -> u32 {{ {i} }}\n"),
        "public": (public, lambda i: f"\npub struct HasteBenchEdit{i}(pub u32);\n"),
    }
    def editor(kind):
        path, text = edits[kind]
        return lambda i: path.write_text(originals[path] + text(i))
    try:
        cold_h = [timed("ws/cold/haste", [haste_bin, "build", root], env=oneshot_env)]
        cold_c = [timed("ws/cold/cargo-check", cargo_check[1], env=cargo_env)]
        results = {}
        for kind in edits:
            results[kind] = edit_loop(f"ws/{kind}", editor(kind), range(1, rounds + 1), [("haste", [haste_bin, "build", root], oneshot_env), cargo_check])
        with daemon("ws", root, daemon_env) as start:
            for kind in edits:
                results[kind].update(edit_loop(f"ws/{kind}-daemon", editor(kind), range(rounds + 1, 2 * rounds + 1), [("haste-daemon", [haste_bin, "build", "--daemon", root], daemon_env)]))
    finally:
        for path, src in originals.items():
            path.write_text(src)
    rows = [("Cold check (`haste build` vs `cargo check --workspace`)", fmt_stat(cold_h), fmt_stat(cold_c), "-", "-"),
            ("Daemon cold start (`haste build --daemon`)", fmt_stat([start]), "-", "-", "-")]
    for kind, label in (("leaf", "Leaf private-item edit"), ("public", "Public type added")):
        r = results[kind]
        rows.append((label, fmt_stat(r["haste-daemon"]), fmt_stat(r["haste"]), fmt_stat(r["cargo-check"]), f"{ratio(r['cargo-check'], r['haste-daemon']):.1f}x"))
    print_table(f"### Workspace edits (`HASTE_BENCH_WORKSPACE`, median (min–max) of {rounds})",
                ["Benchmark", "haste --daemon", "haste one-shot", "cargo check --workspace", "Daemon speedup"], rows)

def tried(key, cmd, env=None, timeout=300):
    try:
        return timed(key, cmd, env=env, timeout=timeout, capture_err=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        if receipt_dir:
            with open(os.path.join(receipt_dir, "errors.log"), "a") as f:
                detail = f"timeout {timeout}s" if isinstance(e, subprocess.TimeoutExpired) else f"exit {e.returncode}: {(e.stderr or '').strip()[:400]}"
                f.write(f"{key}\t{detail}\n")
        return None

def bench_rustc_perf(root):
    import json, shutil
    bench_dir = Path(root) / "collector" / "compile-benchmarks"
    names = sorted(d.name for d in bench_dir.iterdir() if (d / "perf-config.json").is_file()
                   and json.loads((d / "perf-config.json").read_text()).get("category") == "primary")
    rows, covered = [], 0
    for name in names:
        env = isolated_haste_env(f"rustc_perf_{name}")
        subprocess.run([haste_bin, "build", "examples/hello"], env=env, **quiet)
        work = Path(cargo_tmp).resolve() / "rustc-perf" / name
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(bench_dir / name, work)
        opts = json.loads((work / "perf-config.json").read_text()).get("cargo_opts", "").split()
        manifest = str(work / "Cargo.toml")
        subprocess.run([cargo_bin, "fetch", "--locked", "--manifest-path", manifest], env=cargo_env, **quiet)
        full_c = cargo_cmd("check", str(work / "t-full"), manifest, *opts)
        incr_c = cargo_cmd("check", str(work / "t-incr"), manifest, *opts)
        haste_c = [haste_bin, "build", *opts, "--manifest-path", manifest]
        key = f"rustc-perf/{name}"
        r = {"cargo Full": tried(f"{key}/cargo-full", full_c, {**cargo_env, "CARGO_INCREMENTAL": "0"}),
             "cargo IncrFull": tried(f"{key}/cargo-incr-full", incr_c, {**cargo_env, "CARGO_INCREMENTAL": "1"}),
             "haste Full": tried(f"{key}/haste-full", haste_c, env)}
        r["cargo IncrUnchanged"] = tried(f"{key}/cargo-unchanged", incr_c, {**cargo_env, "CARGO_INCREMENTAL": "1"})
        r["haste IncrUnchanged"] = None if r["haste Full"] is None else tried(f"{key}/haste-unchanged", haste_c, env)
        patched = {"cargo": [], "haste": [], "haste --daemon": []}
        for patch in sorted(work.glob("*.patch")):
            apply = lambda rev: subprocess.run(["patch", "-p1", "-s", *(["-R"] if rev else []), "-i", str(patch)], cwd=work, check=True, **quiet)
            apply(False)
            patched["cargo"].append(tried(f"{key}/{patch.stem}/cargo", incr_c, {**cargo_env, "CARGO_INCREMENTAL": "1"}))
            patched["haste"].append(None if r["haste Full"] is None else tried(f"{key}/{patch.stem}/haste", haste_c, env))
            apply(True)
            tried(f"{key}/{patch.stem}/cargo-reset", incr_c, {**cargo_env, "CARGO_INCREMENTAL": "1"})
            if r["haste Full"] is not None:
                tried(f"{key}/{patch.stem}/haste-reset", haste_c, env)
            daemon_c = [haste_bin, "build", "--daemon", *opts, "--manifest-path", manifest]
            if r["haste Full"] is None:
                patched["haste --daemon"].append(None)
                continue
            try:
                with daemon(f"{key}/{patch.stem}", str(work), env, opts):
                    tried(f"{key}/{patch.stem}/haste-daemon-warm", daemon_c, env)
                    apply(False)
                    patched["haste --daemon"].append(tried(f"{key}/{patch.stem}/haste-daemon", daemon_c, env))
                    apply(True)
            except subprocess.CalledProcessError:
                patched["haste --daemon"].append(None)
        for tool, vals in patched.items():
            r[f"{tool} IncrPatched"] = "n/a" if not vals else None if None in vals else statistics.median(vals)
        ok = all(v is not None for k, v in r.items() if k.startswith("haste"))
        covered += ok and r["cargo Full"] is not None
        rows.append((f"`{name}`", *(r[k] if r[k] == "n/a" else fmt_ms(r[k]) if r[k] is not None else "fails" for k in
                    ("haste Full", "cargo Full", "cargo IncrFull", "haste IncrUnchanged", "cargo IncrUnchanged", "haste IncrPatched", "haste --daemon IncrPatched", "cargo IncrPatched"))))
        shutil.rmtree(work, ignore_errors=True)
        if env is not warm_haste_env:
            shutil.rmtree(env["HASTE_HOME"], ignore_errors=True)
    commit = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], stdout=subprocess.PIPE, text=True).stdout.strip()
    print_table(f"### rustc-perf primary benchmarks (`rust-lang/rustc-perf` at `{commit[:12]}`, Check profile, one end-to-end wall-time run per scenario; {covered} / {len(names)} crates check with haste)",
                ["Benchmark", "haste Full", "cargo check Full", "cargo check IncrFull", "haste IncrUnchanged", "cargo IncrUnchanged",
                 "haste IncrPatched", "haste --daemon IncrPatched", "cargo IncrPatched"], rows)

def bench_live():
    live_dir = os.path.join(cargo_tmp, "live")
    main = Path(live_dir) / "src" / "main.rs"
    orig = main.read_text()
    marker, head = '"v1:', "fn handle() -> &'static str {"
    assert marker in orig and head in orig, f"expected {marker!r} and {head!r} in {main}"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    def body():
        try:
            return urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1).read().decode()
        except OSError:
            return ""
    def wait_for(tag, limit):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < limit:
            b = body()
            if f"{tag}:" in b:
                return (time.perf_counter() - t0) * 1000.0, b.split(" ", 1)[0]
            time.sleep(0.001)
        sys.exit(f"live-server never served {tag!r}")
    proc = subprocess.Popen([haste_bin, "run", "--watch", live_dir, "--", f"127.0.0.1:{port}"], env=isolated_haste_env("live"), start_new_session=True, **quiet)
    reload_ms, recover_ms = [], []
    try:
        _, pid = wait_for("v1", live_start_s)
        for i in range(1, rounds + 1):
            tag = f"r{i}"
            main.write_text(orig.replace(marker, f'"{tag}:'))
            ms, got = wait_for(tag, live_edit_s)
            reload_ms.append(ms)
            runs.append(("live/body-edit", i - 1, ms))
            main.write_text(orig.replace(marker, f'"{tag}x:').replace(head, head + ' let _: u32 = "";', 1))
            time.sleep(live_settle_s)
            stale = body()
            assert f"{tag}:" in stale, f"round {i}: compile error stopped the previous code: {stale!r}"
            main.write_text(orig.replace(marker, f'"{tag}y:'))
            ms, got2 = wait_for(f"{tag}y", live_edit_s)
            recover_ms.append(ms)
            runs.append(("live/error-recover", i - 1, ms))
            assert got == pid == got2, f"round {i}: pid changed {pid} -> {got} -> {got2}"
    finally:
        main.write_text(orig)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    print_table(f"### Live hot-reload (`examples/live-server`, save-to-first-changed-response, median (min–max) of {rounds})",
                ["Benchmark", "haste run --watch", "Same PID"], [
                    ("Body edit in `handle()`", fmt_stat(reload_ms), "yes"),
                    ("Compile error, then fix", fmt_stat(recover_ms), "yes"),
                ])

def bench_compute():
    dirs = {"empty": os.path.join(tmp, "empty"), "compute": os.path.join(tmp, "compute")}
    bins = {(name, key): os.path.join(tmp, f"{name}_{key}") for name in dirs for key in ("h", *rustc_variants)}
    procs = []
    for name, src_dir in dirs.items():
        procs.append(subprocess.Popen([haste_bin, "--release", "build", "-o", bins[name, "h"], src_dir], env=warm_haste_env, **quiet))
        for key, flags in rustc_variants.items():
            procs.append(subprocess.Popen(flags + [os.path.join(src_dir, "src", "main.rs"), "-o", bins[name, key]], **quiet))
    if any(p.wait() != 0 for p in procs):
        sys.exit(1)
    keys = ("h", *rustc_variants)
    base = {}
    for key in keys:
        output_of([bins["empty", key]])
        base[key] = statistics.median(samples(baseline_rounds, f"compute/empty/{key}", [bins["empty", key]]))
    rows = []
    for work in workloads:
        cmds = [(key, [bins["compute", key], work, str(mult)]) for key in keys]
        outs = {key: output_of(cmd) for key, cmd in cmds}
        if len(set(outs.values())) != 1:
            sys.exit(f"MISMATCH on {work}: {outs}")
        times = {key: [] for key in keys}
        for r in range(rounds):
            for key, cmd in cmds[r % 3:] + cmds[:r % 3]:
                times[key].append(timed(f"compute/{work}/{key}", cmd, expect=outs[key]))
        h, c, m = (times[k] for k in keys)
        rows.append((f"`{work}`", fmt_stat(h, base["h"]), fmt_stat(c, base["c"]), f"{ratio(h, c, base['h'], base['c']):.2f}x",
                     fmt_stat(m, base["m"]), f"{ratio(h, m, base['h'], base['m']):.2f}x",
                     " / ".join(fmt_ms(statistics.median(times[k])) for k in keys), f"exact match (`{outs['h']}`)"))
    scale_label = f"long ({mult}x)" if bench_long else "default"
    print()
    print(f"`rustc` flags: `{' '.join(rustc_variants['c'][1:])}`; matched adds `{' '.join(rustc_variants['m'][len(rustc_o3):])}`. "
          f"`haste --release` uses host CPU features by default, so both `rustc` builds use `target-cpu=native`.")
    print(f"Empty-main startup baseline (median of {baseline_rounds}, warmed): "
          + " | ".join(f"{k} = {fmt_ms(base[k])}" for k in keys))
    print_table(f"### AOT Codegen Runtime (net = raw − empty-main baseline, median (min–max) of {rounds}, warmed, scale={scale_label})",
                ["Workload", "haste --release net", "rustc -O3 native net", "haste / -O3", "rustc matched net", "haste / matched", "raw median h / c / m", "Output"], rows)

sections = {"build": bench_build, "self": bench_self, "compute": bench_compute}
if os.name == "posix":
    sections["live"] = bench_live
workspace_root = os.environ.get("HASTE_BENCH_WORKSPACE")
if workspace_root:
    sections["workspace"] = lambda: bench_workspace(workspace_root)
elif suite == "workspace":
    sys.exit("workspace needs HASTE_BENCH_WORKSPACE, HASTE_BENCH_LEAF and HASTE_BENCH_PUBLIC")
rustc_perf_root = os.environ.get("HASTE_RUSTC_PERF")
if rustc_perf_root:
    sections["rustc-perf"] = lambda: bench_rustc_perf(rustc_perf_root)
elif suite == "rustc-perf":
    sys.exit("rustc-perf needs HASTE_RUSTC_PERF set to a rust-lang/rustc-perf checkout")
for name, run in sections.items():
    if suite in ("all", name):
        run()
PYEOF
printf '\nReceipt: %s\n' "$receipt_dir"
