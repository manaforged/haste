#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export HASTE_BIN="${HASTE_BIN:-${HASTE:-}}"
set +e
source scripts/cargo.sh
set -e

usage() {
    cat >&2 <<'EOF'
Usage: scripts/rustc-ui.sh [TESTS_UI_DIR] [--borrowck | --run-pass | --all] [--limit N] [--aot] [-j N]

Test haste against official rust-lang/rust tests/ui/ test files.
If TESTS_UI_DIR is omitted, uses $RUSTC_TESTS_DIR.

To fetch tests/ui/ sparsely without cloning the full rust-lang/rust history:
  git clone --depth=1 --filter=blob:none --sparse https://github.com/rust-lang/rust.git
  cd rust && git sparse-checkout set tests/ui

Options:
  --borrowck    Test negative borrow-checker tests (tests/ui/borrowck/)
  --run-pass    Test pass tests (run-pass, check-pass, build-pass)
  --all         Run both --borrowck and --run-pass (default)
  --limit N     Test at most N candidate files per suite
  --aot         Also verify AOT compilation & execution (haste --release build -o) for --run-pass
  -j, --jobs N  Number of parallel workers (default: CPU count)
  -h, --help    Show this help

Environment:
  HASTE_UI_TIMEOUT   Seconds per compile or run step (default 30)
  HASTE_UI_EDITION   Edition override, clamped into //@ edition ranges like
                     compiletest --edition (default: rustc default 2015)
  HASTE_RECEIPTS     Receipt root (default receipts); see scripts/bench.sh receipt
EOF
}

ui_timeout="${HASTE_UI_TIMEOUT:-30}"
ui_edition="${HASTE_UI_EDITION:-}"
tests_dir="${RUSTC_TESTS_DIR:-}"
mode="all"
limit=0
run_aot=0
jobs=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --borrowck)
            mode="borrowck"
            shift
            ;;
        --run-pass)
            mode="run-pass"
            shift
            ;;
        --all)
            mode="all"
            shift
            ;;
        --aot)
            run_aot=1
            shift
            ;;
        --limit)
            [ "$#" -ge 2 ] || { echo "error: --limit requires a value" >&2; exit 2; }
            limit="$2"
            shift 2
            ;;
        --limit=*)
            limit="${1#*=}"
            shift
            ;;
        -j|--jobs)
            [ "$#" -ge 2 ] || { echo "error: $1 requires a value" >&2; exit 2; }
            jobs="$2"
            shift 2
            ;;
        --jobs=*)
            jobs="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "error: unknown option: $1" >&2
            usage
            exit 2
            ;;
        *)
            tests_dir="$1"
            shift
            ;;
    esac
done

for value in "$limit" "$jobs" "$ui_timeout"; do
    case "$value" in
        ''|*[!0-9]*)
            echo "error: --limit, --jobs and HASTE_UI_TIMEOUT must be non-negative integers: $value" >&2
            exit 2
            ;;
    esac
done

if [ -z "$tests_dir" ] || [ ! -d "$tests_dir" ]; then
    echo "error: valid tests/ui directory not provided (got: '${tests_dir:-<empty>}')" >&2
    usage
    exit 2
fi

if ! command -v rustc >/dev/null 2>&1; then
    echo "error: rustc not found in PATH" >&2
    exit 2
fi

tests_dir=$(cd "$tests_dir" && pwd)

if [ "$jobs" -eq 0 ]; then
    jobs=$(cpu_count)
fi
[ "$jobs" -lt 1 ] && jobs=1

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

build_haste </dev/null >"$tmp/build.err" 2>&1 || {
    cat "$tmp/build.err" >&2
    echo "error: haste did not build" >&2
    exit 2
}
HASTE_BIN="${HASTE_BIN:-${CARGO_TARGET_DIR:-target}/release/haste}"
export HASTE_BIN

suite_rev=$(git -C "$tests_dir" rev-parse HEAD 2>/dev/null || echo unknown)
suite_dirty=$([ -z "$(git -C "$tests_dir" status --porcelain --untracked-files=no -- . 2>/dev/null)" ] && echo 0 || echo 1)
receipt_dir=$(bash scripts/bench.sh receipt ui \
    "suite_rev=$suite_rev" "suite_dirty=$suite_dirty" "mode=$mode" "aot=$run_aot" "limit=$limit" \
    "timeout_secs=$ui_timeout" "edition_override=${ui_edition:-none}")

with_timeout() {
    perl -e '
        my $secs = shift;
        my $pid = fork // die "fork failed: $!\n";
        if (!$pid) { setpgrp(0, 0); exec @ARGV or die "exec failed: $!\n"; }
        setpgrp($pid, $pid);
        sub tree {
            my %kids;
            for (`ps -A -o pid= -o ppid=`) {
                my ($p, $pp) = split;
                push @{$kids{$pp}}, $p if defined $pp;
            }
            my @all;
            my @queue = @_;
            while (@queue) {
                my $p = shift @queue;
                push @all, $p;
                push @queue, @{$kids{$p} || []};
            }
            return @all;
        }
        my $status;
        my $timed_out = !eval {
            local $SIG{ALRM} = sub { die "timeout\n" };
            alarm $secs;
            waitpid($pid, 0);
            $status = $?;
            alarm 0;
            1;
        };
        if ($timed_out) {
            my @doomed = tree($pid);
            kill "KILL", -$pid;
            kill "KILL", @doomed;
            waitpid($pid, 0);
            exit 142;
        }
        kill "KILL", -$pid if kill 0, -$pid;
        exit(($status & 127) ? 128 + ($status & 127) : $status >> 8);
    ' "$ui_timeout" "$@"
}

discover_suite() {
    local suite=$1 search_root=$2 limit=$3 suite_tmp=$4
    find "$search_root" -type f -name '*.rs' ! -path '*/auxiliary/*' | sort | perl -e '
        use strict;
        use warnings;
        my ($suite, $limit, $edition_cfg, $cand_path, $counts_path) = @ARGV;
        my @editions = (2015, 2018, 2021, 2024);
        sub resolve_edition {
            my ($spec) = @_;
            return $edition_cfg || $editions[0] unless defined $spec;
            return undef if $spec eq "future";
            return $spec if $spec =~ /^\d+$/;
            my ($lo, $hi) = $spec =~ /^(\d+)\.\.(\d*)$/ or return undef;
            return $lo if !$edition_cfg || $edition_cfg < $lo;
            return $edition_cfg if !length $hi || $edition_cfg < $hi;
            my @below = grep { $_ >= $lo && $_ < $hi } @editions;
            return @below ? $below[-1] : $lo;
        }
        open my $cand_fh, ">", $cand_path or die "open $cand_path: $!";
        my ($total, $s_none, $s_feat, $s_aux, $s_flags, $s_rev, $s_only, $s_other, $s_limit, $cands) = (0) x 10;
        while (my $file = <STDIN>) {
            chomp $file;
            next unless length $file;
            $total++;
            open my $fh, "<", $file or do { $s_other++; next; };
            my ($has_feat, $has_aux, $has_flags, $has_rev, $has_only, $has_extern) = (0) x 6;
            my ($has_err_anno, $has_fail_dir, $has_run_or_main, $has_rev_only, $anywhere) = (0) x 5;
            my (@revs, %rev_spec, $base_spec);
            my ($lineno, $prev_target) = (0, undef);
            my (@expected_lines, %seen_line);
            while (my $line = <$fh>) {
                $lineno++;
                $has_feat = 1 if $line =~ /#!\[feature\(/;
                $has_aux = 1 if $line =~ m{//\@\s*(?:aux-build|aux-crate|aux-bin):};
                $has_flags = 1 if $line =~ m{//\@\s*compile-flags:};
                if ($line =~ m{//\@\s*revisions:\s*(.*)$}) {
                    $has_rev = 1;
                    @revs = grep { length } split /[\s,]+/, $1;
                }
                if ($line =~ m{//\@\s*edition\s*:\s*(\S+)}) {
                    $base_spec = $1;
                } elsif ($line =~ m{//\@\[([^\]]*)\]\s*edition\s*:\s*(\S+)}) {
                    my $spec = $2;
                    $rev_spec{$_} = $spec for grep { length } split /[\s,]+/, $1;
                }
                $has_err_anno = 1 if $line =~ m{//\[[^\]]*\]~};
                $has_rev_only = 1 if $line =~ m{//\@\[[^\]]*\]\s*(?!(?:run-pass|check-pass|build-pass|edition)\b)};
                $has_only = 1 if $line =~ m{//\@\s*(?:only-|ignore-)};
                if ($line =~ /^\s*(?:pub\s+)?extern\s+crate\s+/ && $line !~ /extern\s+crate\s+(?:std|core|alloc)\s*;/) {
                    $has_extern = 1;
                }
                $has_err_anno = 1 if $line =~ m{//~(?:\[[^\]]*\])?(?:\^+|[vV]+|\||\?)?\s*ERROR\b};
                $has_fail_dir = 1 if $line =~ m{//\@\s*(?:check-fail|build-fail|run-fail|compile-fail)\b};
                $has_run_or_main = 1 if $line =~ m{//\@\s*run-pass\b} || $line =~ /(?:^|[^A-Za-z0-9_])fn\s+main\s*\(/;
                next unless $suite eq "borrowck";
                if ($line =~ m{//~(?:\[[^\]]*\])?\?\s*(\w+)}) {
                    $anywhere = 1 if $1 eq "ERROR";
                    $prev_target = undef;
                } elsif ($line =~ m{//~(?:\[[^\]]*\])?(\^+|[vV]+|\|)?\s*(ERROR|NOTE|HELP|WARN(?:ING)?)\b}) {
                    my ($marker, $kind) = (defined($1) ? $1 : "", $2);
                    my $target = $lineno;
                    if ($marker eq "|") {
                        $target = $prev_target if defined $prev_target;
                    } elsif ($marker =~ /^\^+$/) {
                        $target = $lineno - length($marker);
                        $target = 1 if $target < 1;
                    } elsif ($marker =~ /^[vV]+$/) {
                        $target = $lineno + length($marker);
                    }
                    $prev_target = $target;
                    push @expected_lines, $target if $kind eq "ERROR" && !$seen_line{$target}++;
                }
            }
            close $fh;
            if ($suite eq "borrowck") {
                if (!$has_err_anno) { $s_none++; next; }
            } elsif ($has_err_anno || $has_fail_dir || !$has_run_or_main) {
                $s_none++;
                next;
            }
            if ($has_feat) { $s_feat++; next; }
            if ($has_aux) { $s_aux++; next; }
            if ($has_flags) { $s_flags++; next; }
            if ($has_rev && ($suite eq "borrowck" || $has_rev_only || !@revs)) { $s_rev++; next; }
            if ($has_only) { $s_only++; next; }
            my $base = resolve_edition($base_spec);
            my @rev_eds = map { [$_, exists $rev_spec{$_} ? resolve_edition($rev_spec{$_}) : $base] } @revs;
            if ($has_extern || !defined $base || grep { !defined $_->[1] } @rev_eds) { $s_other++; next; }
            if ($limit > 0 && $cands >= $limit) { $s_limit++; next; }
            $cands++;
            print $cand_fh join("|", $file, join(",", @expected_lines), join(" ", @revs), $base,
                join(" ", map { "$_->[0]=$_->[1]" } @rev_eds), $anywhere), "\n";
        }
        close $cand_fh;
        open my $cnt_fh, ">", $counts_path or die "open $counts_path: $!";
        print $cnt_fh join("\t", $total - $s_none, $s_feat, $s_aux, $s_flags, $s_rev, $s_only, $s_other, $s_limit, $cands), "\n";
        close $cnt_fh;
    ' "$suite" "$limit" "$ui_edition" "$suite_tmp/candidates.tsv" "$suite_tmp/counts.tsv"
}

borrow_verdict() {
    perl -e '
        use strict;
        use warnings;
        my ($expected_csv, $anywhere, $combined_path) = @ARGV;
        my %want = map { $_ => 1 } grep { length } split /,/, $expected_csv;
        my ($lax, $in_borrow, %got) = (0, 0);
        open my $fh, "<", $combined_path or die "open $combined_path: $!";
        while (my $line = <$fh>) {
            if ($line =~ /^error\[borrow\]:/) {
                ($lax, $in_borrow) = (1, 1);
            } elsif ($line =~ /^(?:error|warning|note)(?:\[[^\]]*\])?:/) {
                $in_borrow = 0;
            } elsif ($in_borrow && $line =~ m{^\s*-->\s+(.+):(\d+):(\d+)\s*$}) {
                $in_borrow = 0;
                my ($path, $at) = ($1, $2);
                $got{$at} = 1 if $path =~ m{(?:^|[\\/])src[\\/](?:main|lib)\.rs$};
            }
        }
        my $covered = !grep { !$got{$_} } keys %want;
        my $no_extra = !grep { !$want{$_} } keys %got;
        my $strict = ($lax && (%want || $anywhere) && $covered && $no_extra) ? 1 : 0;
        print "$strict $lax\n";
    ' "$1" "$2" "$3"
}

write_crate() {
    local dir=$1 pkg=$2 src_file=$3 crate_type=$4 edition=$5
    mkdir -p "$dir/src"
    printf '[package]\nname = "%s"\nversion = "0.1.0"\nedition = "%s"\n' "$pkg" "$edition" >"$dir/Cargo.toml"
    printf 'version = 4\n\n[[package]]\nname = "%s"\nversion = "0.1.0"\n' "$pkg" >"$dir/Cargo.lock"
    if [ "$crate_type" = "bin" ]; then
        cp "$src_file" "$dir/src/main.rs"
    else
        cp "$src_file" "$dir/src/lib.rs"
    fi
}

is_crash() {
    local status=$1 log_file=$2
    if [ "$status" -eq 0 ]; then
        return 1
    fi
    if [ "$status" -ge 128 ]; then
        return 0
    fi
    if [ -s "$log_file" ] && grep -Eq 'panicked at|fatal runtime error|SIGSEGV|Segmentation fault' "$log_file"; then
        return 0
    fi
    return 1
}

rel_path() {
    local file=$1
    printf '%s\n' "${file#"$tests_dir"/}"
}

normalized_eq() {
    perl -e '
        my ($act, $exp, $repl, @lits) = @ARGV;
        my $re = join("|", map { quotemeta } sort { length($b) <=> length($a) } grep { length } @lits);
        my $norm = sub {
            local $/;
            open my $fh, "<", $_[0] or return "";
            my $s = <$fh>;
            $s =~ s/$re/$repl/g if length $re;
            return $s;
        };
        exit($norm->($act) eq $norm->($exp) ? 0 : 1);
    ' "$@"
}

stdout_matches() {
    local actual=$1 expected=$2 work=$3 haste_nodot=${HASTE_BIN#./}
    cmp -s "$actual" "$expected" && return 0
    normalized_eq "$actual" "$expected" "<BIN>" \
        "$work/rustc_bin" "$work/aot_bin" "$work/haste_bin" "$HASTE_BIN" "./$haste_nodot" "$haste_nodot" "${HASTE_BIN##*/}"
}

verify_stdout() {
    local actual=$1 work=$2 label=$3 pass_kind=$4 rel=$5 res_file=$6
    if stdout_matches "$actual" "$work/rustc.out" "$work"; then
        return 0
    fi
    local r2=0
    with_timeout "$work/rustc_bin" </dev/null >"$work/rustc2.out" 2>/dev/null || r2=$?
    if [ "$r2" -ne 0 ] || cmp -s "$work/rustc.out" "$work/rustc2.out"; then
        printf 'FAIL\t%s\t%s\t%s stdout mismatch\n' "$pass_kind" "$rel" "$label" >"$res_file"
        return 1
    fi
    printf 'SKIP\t%s\t%s\tnondeterministic stdout\n' "$pass_kind" "$rel" >"$res_file"
    return 1
}

run_borrowck_one() {
    local file=$1 work=$2 res_file=$3 expected_lines=$4 edition=$5 anywhere=$6
    local rel crate_type="lib" r_status=0 h_status=0 strict lax
    rel=$(rel_path "$file")
    mkdir -p "$work/rustc_out"

    if grep -Eq '^[[:space:]]*(pub[[:space:]]+)?(async[[:space:]]+)?(unsafe[[:space:]]+)?fn[[:space:]]+main[[:space:]]*\(' "$file"; then
        crate_type="bin"
    fi

    with_timeout rustc --edition="$edition" --crate-type="$crate_type" --out-dir "$work/rustc_out" "$file" </dev/null >/dev/null 2>"$work/rustc.err" || r_status=$?
    if [ "$r_status" -eq 0 ]; then
        printf 'SKIP\tborrowck\t%s\trustc accepted under edition %s\n' "$rel" "$edition" >"$res_file"
        return 0
    fi

    write_crate "$work/crate" "ui_test" "$file" "$crate_type" "$edition"
    with_timeout "$HASTE_BIN" check "$work/crate" </dev/null >"$work/haste.out" 2>"$work/haste.err" || h_status=$?
    cat "$work/haste.out" "$work/haste.err" >"$work/haste.combined"

    if is_crash "$h_status" "$work/haste.combined"; then
        printf 'CRASH\tborrowck\t%s\texit %s\n' "$rel" "$h_status" >"$res_file"
        return 0
    fi
    if [ "$h_status" -eq 0 ]; then
        printf 'FAIL\tborrowck\t%s\taccepted\n' "$rel" >"$res_file"
        return 0
    fi
    read -r strict lax < <(borrow_verdict "$expected_lines" "$anywhere" "$work/haste.combined")
    if [ "$strict" = "1" ]; then
        printf 'PASS\tborrowck\t%s\tborrow diagnostics on exactly the expected lines\n' "$rel" >"$res_file"
    elif [ "$lax" = "1" ]; then
        printf 'MISS\tborrowck\t%s\tborrow diagnostic on other lines than //~ ERROR %s\n' "$rel" "${expected_lines:-<unlocated>}" >"$res_file"
    else
        local reason
        reason=$(grep -Em1 '^(error|Error)' "$work/haste.combined" || true)
        reason=$(printf '%s' "$reason" | tr '\t' ' ' | cut -c1-120)
        printf 'OTHER\tborrowck\t%s\t%s\n' "$rel" "${reason:-non-borrow error}" >"$res_file"
    fi
}

run_pass_one() {
    local file=$1 work=$2 res_file=$3 revs=$4 edition=$5 rev_editions=$6 rev kind pair rev_edition
    if [ -z "$revs" ]; then
        run_pass_cfg "$file" "$work" "$res_file" "" "$edition"
        return 0
    fi
    for rev in $revs; do
        rev_edition=$edition
        for pair in $rev_editions; do
            [ "${pair%%=*}" = "$rev" ] && rev_edition=${pair#*=}
        done
        run_pass_cfg "$file" "$work/$rev" "$res_file.$rev" "$rev" "$rev_edition"
        kind=$(cut -f1 "$res_file.$rev")
        if [ "$kind" != "PASS" ]; then
            awk -v r="$rev" 'BEGIN { FS = OFS = "\t" } { $4 = $4 " (revision " r ")"; print }' "$res_file.$rev" >"$res_file"
            rm -f "$res_file".*
            return 0
        fi
    done
    mv "$res_file.$rev" "$res_file"
    rm -f "$res_file".*
}

run_pass_cfg() {
    local file=$1 work=$2 res_file=$3 cfg=$4 edition=$5
    local -a rustc_cfg=() haste_env=()
    if [ -n "$cfg" ]; then
        rustc_cfg=(--cfg "$cfg")
        haste_env=(env RUSTFLAGS="--cfg $cfg")
    fi
    local rel r_build=0 r_status=0 h_status=0 aot_b=0 aot_r=0 pass_kind="run-pass"
    local -a haste_cmd=(-q check)
    rel=$(rel_path "$file")
    mkdir -p "$work/rustc_out"

    if ! grep -Eq '//@[[:space:]]*run-pass' "$file"; then
        if grep -Eq '//@[[:space:]]*check-pass' "$file"; then
            pass_kind="check-pass"
        elif grep -Eq '//@[[:space:]]*build-pass' "$file"; then
            pass_kind="build-pass"
            haste_cmd=(-q build -o "$work/build_bin")
        fi
    fi

    with_timeout rustc --edition="$edition" ${rustc_cfg[@]+"${rustc_cfg[@]}"} --out-dir "$work/rustc_out" -o "$work/rustc_bin" "$file" </dev/null >/dev/null 2>"$work/rustc.err" || r_build=$?
    if [ "$r_build" -ne 0 ]; then
        printf 'SKIP\t%s\t%s\trustc failed under edition %s\n' "$pass_kind" "$rel" "$edition" >"$res_file"
        return 0
    fi

    write_crate "$work/crate" "ui_test" "$file" "bin" "$edition"
    with_timeout ${haste_env[@]+"${haste_env[@]}"} "$HASTE_BIN" "${haste_cmd[@]}" "$work/crate" </dev/null >"$work/haste.out" 2>"$work/haste.err" || h_status=$?
    if is_crash "$h_status" "$work/haste.err"; then
        printf 'CRASH\t%s\t%s\t%s crash (exit %s)\n' "$pass_kind" "$rel" "${haste_cmd[1]}" "$h_status" >"$res_file"
        return 0
    fi
    if [ "$h_status" -ne 0 ]; then
        printf 'FAIL\t%s\t%s\t%s failed (exit %s)\n' "$pass_kind" "$rel" "${haste_cmd[1]}" "$h_status" >"$res_file"
        return 0
    fi
    if [ "$pass_kind" = "build-pass" ] && [ ! -x "$work/build_bin" ]; then
        printf 'FAIL\t%s\t%s\tbuild -o wrote no executable\n' "$pass_kind" "$rel" >"$res_file"
        return 0
    fi
    if grep -Eq '^error' "$work/haste.err"; then
        printf 'FAIL\t%s\t%s\tcompiler reported an error with exit 0\n' "$pass_kind" "$rel" >"$res_file"
        return 0
    fi

    if [ "$pass_kind" = "run-pass" ]; then
        with_timeout "$work/rustc_bin" </dev/null >"$work/rustc.out" 2>"$work/rustc.run_err" || r_status=$?
        if [ "$r_status" -ne 0 ] && grep -Eq '//@[[:space:]]*run-pass' "$file"; then
            printf 'SKIP\t%s\t%s\trustc run failed on //@ run-pass (exit %s)\n' "$pass_kind" "$rel" "$r_status" >"$res_file"
            return 0
        fi

        h_status=0
        with_timeout ${haste_env[@]+"${haste_env[@]}"} "$HASTE_BIN" run "$work/crate" </dev/null >"$work/haste.out" 2>"$work/haste.run_err" || h_status=$?
        if is_crash "$h_status" "$work/haste.run_err"; then
            printf 'CRASH\t%s\t%s\tjit crash (exit %s)\n' "$pass_kind" "$rel" "$h_status" >"$res_file"
            return 0
        fi
        if [ "$h_status" -ne "$r_status" ]; then
            printf 'FAIL\t%s\t%s\tjit exit %s vs rustc %s\n' "$pass_kind" "$rel" "$h_status" "$r_status" >"$res_file"
            return 0
        fi
        verify_stdout "$work/haste.out" "$work" "jit" "$pass_kind" "$rel" "$res_file" || return 0
    fi

    if [ "$run_aot" -eq 1 ]; then
        with_timeout ${haste_env[@]+"${haste_env[@]}"} "$HASTE_BIN" --release build -o "$work/aot_bin" "$work/crate" </dev/null >/dev/null 2>"$work/aot.err" || aot_b=$?
        if is_crash "$aot_b" "$work/aot.err"; then
            printf 'CRASH\t%s\t%s\taot build crash (exit %s)\n' "$pass_kind" "$rel" "$aot_b" >"$res_file"
            return 0
        fi
        if [ "$aot_b" -ne 0 ]; then
            printf 'FAIL\t%s\t%s\taot build failed (exit %s)\n' "$pass_kind" "$rel" "$aot_b" >"$res_file"
            return 0
        fi
        if [ "$pass_kind" = "run-pass" ]; then
            with_timeout "$work/aot_bin" </dev/null >"$work/aot.out" 2>"$work/aot.run_err" || aot_r=$?
            if [ "$aot_r" -ne "$r_status" ]; then
                printf 'FAIL\t%s\t%s\taot exit %s vs rustc %s\n' "$pass_kind" "$rel" "$aot_r" "$r_status" >"$res_file"
                return 0
            fi
            verify_stdout "$work/aot.out" "$work" "aot" "$pass_kind" "$rel" "$res_file" || return 0
        fi
    fi

    printf 'PASS\t%s\t%s\t%s\n' "$pass_kind" "$rel" "$pass_kind" >"$res_file"
}

pct() {
    awk -v p="$1" -v t="$2" 'BEGIN { if (t > 0) printf "%.1f%%", (p * 100.0) / t; else printf "0.0%%" }'
}

run_suite() {
    local suite=$1
    local search_root="$tests_dir"
    local candidates=() cand_lines=() cand_revs=() cand_eds=() cand_rev_eds=() cand_anywhere=()
    local file expected_lines revs edition rev_eds anywhere

    if [ "$suite" = "borrowck" ] && [ -d "$tests_dir/borrowck" ]; then
        search_root="$tests_dir/borrowck"
    fi

    local suite_tmp="$tmp/$suite"
    mkdir -p "$suite_tmp/work" "$suite_tmp/res"

    discover_suite "$suite" "$search_root" "$limit" "$suite_tmp"

    local discovered_total=0 s_feat=0 s_aux=0 s_flags=0 s_rev=0 s_only=0 s_other=0 s_limit=0 cand_count=0
    IFS=$'\t' read -r discovered_total s_feat s_aux s_flags s_rev s_only s_other s_limit cand_count <"$suite_tmp/counts.tsv"

    while IFS='|' read -r file expected_lines revs edition rev_eds anywhere; do
        [ -n "$file" ] || continue
        candidates+=("$file")
        cand_lines+=("${expected_lines:-}")
        cand_revs+=("${revs:-}")
        cand_eds+=("$edition")
        cand_rev_eds+=("${rev_eds:-}")
        cand_anywhere+=("${anywhere:-0}")
    done <"$suite_tmp/candidates.tsv"

    local total="${#candidates[@]}"
    local worker_jobs="$jobs"
    [ "$worker_jobs" -gt "$total" ] && worker_jobs="$total"
    [ "$worker_jobs" -lt 1 ] && worker_jobs=1

    if [ "$total" -gt 0 ]; then
        local w i
        for ((w = 0; w < worker_jobs; w++)); do
            (
                for ((i = 0; i < total; i++)); do
                    mkdir "$suite_tmp/claim.$i" 2>/dev/null || continue
                    if [ "$suite" = "borrowck" ]; then
                        run_borrowck_one "${candidates[$i]}" "$suite_tmp/work/$i" "$suite_tmp/res/$i.res" "${cand_lines[$i]}" "${cand_eds[$i]}" "${cand_anywhere[$i]}"
                    else
                        run_pass_one "${candidates[$i]}" "$suite_tmp/work/$i" "$suite_tmp/res/$i.res" "${cand_revs[$i]}" "${cand_eds[$i]}" "${cand_rev_eds[$i]}"
                    fi
                done
            ) &
        done
        wait
    fi

    local ran=0 passed=0 lax=0 other_err=0 failed=0 crashed=0
    local rp_ran=0 rp_passed=0 rp_failed=0 rp_crashed=0
    local cb_ran=0 cb_passed=0 cb_failed=0 cb_crashed=0
    local kind subkind name reason
    for ((i = 0; i < total; i++)); do
        cat "$suite_tmp/res/$i.res" >>"$receipt_dir/results.tsv"
        IFS=$'\t' read -r kind subkind name reason <"$suite_tmp/res/$i.res"
        if [ "$kind" = "SKIP" ]; then
            s_other=$((s_other + 1))
            continue
        fi
        ran=$((ran + 1))
        local group=cb
        [ "$subkind" = "run-pass" ] && group=rp
        [ "$suite" != "borrowck" ] && eval "${group}_ran=\$((${group}_ran + 1))"
        case "$kind" in
            PASS)
                passed=$((passed + 1))
                lax=$((lax + 1))
                [ "$suite" != "borrowck" ] && eval "${group}_passed=\$((${group}_passed + 1))"
                ;;
            MISS)
                failed=$((failed + 1))
                lax=$((lax + 1))
                printf '%s\t%s\t%s\n' "$subkind" "$name" "$reason" >>"$tmp/failures.tsv"
                ;;
            OTHER)
                other_err=$((other_err + 1))
                printf '%s\t%s\tother-err: %s\n' "$subkind" "$name" "$reason" >>"$tmp/failures.tsv"
                ;;
            FAIL)
                failed=$((failed + 1))
                [ "$suite" != "borrowck" ] && eval "${group}_failed=\$((${group}_failed + 1))"
                printf '%s\t%s\t%s\n' "$subkind" "$name" "$reason" >>"$tmp/failures.tsv"
                ;;
            CRASH)
                crashed=$((crashed + 1))
                [ "$suite" != "borrowck" ] && eval "${group}_crashed=\$((${group}_crashed + 1))"
                printf '%s\t%s\t%s (crash)\n' "$subkind" "$name" "$reason" >>"$tmp/failures.tsv"
                ;;
        esac
    done

    local suite_skipped=$((s_feat + s_aux + s_flags + s_rev + s_only + s_other + s_limit))
    local rate
    rate=$(pct "$passed" "$ran")

    local skip_detail="feature=$s_feat aux-build=$s_aux compile-flags=$s_flags revisions=$s_rev only/ignore=$s_only other=$s_other"
    if [ "$s_limit" -gt 0 ]; then
        skip_detail="$skip_detail limit=$s_limit"
    fi
    if [ "$suite" = "borrowck" ]; then
        printf '| %s | %d | %d | %d | %d | %d | %d | %d | %d | %s |\n' \
            "$suite" "$discovered_total" "$suite_skipped" "$ran" "$passed" "$lax" "$other_err" "$failed" "$crashed" "$rate" >>"$tmp/summary.rows"
        printf -- '- `%s`: total=%d skipped=%d (%s) ran=%d passed=%d lax=%d other-err=%d failed=%d crashed=%d\n' \
            "$suite" "$discovered_total" "$suite_skipped" "$skip_detail" "$ran" "$passed" "$lax" "$other_err" "$failed" "$crashed" >>"$tmp/breakdown.lines"
        borrow_ran=$ran
        borrow_strict=$passed
        borrow_lax=$lax
    else
        printf '| pass (all) | %d | %d | %d | %d | - | %d | %d | %d | %s |\n' \
            "$discovered_total" "$suite_skipped" "$ran" "$passed" "$other_err" "$failed" "$crashed" "$rate" >>"$tmp/summary.rows"
        printf '|   run-pass | - | - | %d | %d | - | 0 | %d | %d | %s |\n' \
            "$rp_ran" "$rp_passed" "$rp_failed" "$rp_crashed" "$(pct "$rp_passed" "$rp_ran")" >>"$tmp/summary.rows"
        printf '|   check/build-pass | - | - | %d | %d | - | 0 | %d | %d | %s |\n' \
            "$cb_ran" "$cb_passed" "$cb_failed" "$cb_crashed" "$(pct "$cb_passed" "$cb_ran")" >>"$tmp/summary.rows"
        printf -- '- `pass`: total=%d skipped=%d (%s) ran=%d passed=%d failed=%d crashed=%d (run-pass: ran=%d passed=%d failed=%d crashed=%d; check/build-pass: ran=%d passed=%d failed=%d crashed=%d)\n' \
            "$discovered_total" "$suite_skipped" "$skip_detail" "$ran" "$passed" "$failed" "$crashed" \
            "$rp_ran" "$rp_passed" "$rp_failed" "$rp_crashed" \
            "$cb_ran" "$cb_passed" "$cb_failed" "$cb_crashed" >>"$tmp/breakdown.lines"
        pass_rp_ran=$rp_ran
        pass_rp_passed=$rp_passed
        pass_cb_ran=$cb_ran
        pass_cb_passed=$cb_passed
    fi

    local stable_total=$((discovered_total - s_feat))
    printf -- '- `%s` coverage: passed %d of %d tests (%s); %d of %d tests without `#![feature]` (%s)\n' \
        "$suite" "$passed" "$discovered_total" "$(pct "$passed" "$discovered_total")" \
        "$passed" "$stable_total" "$(pct "$passed" "$stable_total")" >>"$tmp/breakdown.lines"

    sum_discovered_total=$((sum_discovered_total + discovered_total))
    total_ran=$((total_ran + ran))
    total_passed=$((total_passed + passed))
    total_other=$((total_other + other_err))
    total_failed=$((total_failed + failed))
    total_crashed=$((total_crashed + crashed))
}

report() {
    cat "$receipt_dir/header.md"
    printf 'Default edition: %s (compiletest RUSTC_DEFAULT unless HASTE_UI_EDITION)\n\n' "${ui_edition:-2015}"
    printf '| Suite | Total | Skipped | Ran | Passed | Lax | OtherErr | Failed | Crashed | Pass Rate |\n'
    printf '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    cat "$tmp/summary.rows"
    if [ "$mode" = "all" ]; then
        printf '| **total** | **%d** | **%d** | **%d** | **%d** | - | **%d** | **%d** | **%d** | **%s** |\n' \
            "$sum_discovered_total" "$((sum_discovered_total - total_ran))" "$total_ran" "$total_passed" \
            "$total_other" "$total_failed" "$total_crashed" "$(pct "$total_passed" "$total_ran")"
    fi

    printf '\n### Suite Breakdown\n\n'
    cat "$tmp/breakdown.lines"

    if [ "$mode" = "borrowck" ] || [ "$mode" = "all" ]; then
        printf '\nBorrowck accuracy: strict=%d/%d (%s) lax=%d/%d (%s)\n' \
            "$borrow_strict" "$borrow_ran" "$(pct "$borrow_strict" "$borrow_ran")" \
            "$borrow_lax" "$borrow_ran" "$(pct "$borrow_lax" "$borrow_ran")"
    fi

    if [ "$mode" = "run-pass" ] || [ "$mode" = "all" ]; then
        local pass_mode="jit"
        [ "$run_aot" -eq 1 ] && pass_mode="jit+aot"
        printf '\nPass accuracy (%s): run-pass=%d/%d (%s) check/build-pass=%d/%d (%s)\n' \
            "$pass_mode" \
            "$pass_rp_passed" "$pass_rp_ran" "$(pct "$pass_rp_passed" "$pass_rp_ran")" \
            "$pass_cb_passed" "$pass_cb_ran" "$(pct "$pass_cb_passed" "$pass_cb_ran")"
    fi

    if [ -s "$tmp/failures.tsv" ]; then
        printf '\n### Top 10 Failing Tests\n\n'
        head -n 10 "$tmp/failures.tsv" | while IFS=$'\t' read -r f_suite f_name f_reason; do
            printf -- '- `[%s]` `%s` — %s\n' "$f_suite" "$f_name" "$f_reason"
        done
    fi
    printf '\nReceipt: %s\n' "$receipt_dir"
}

: >"$tmp/failures.tsv"
: >"$tmp/summary.rows"
: >"$tmp/breakdown.lines"
: >"$receipt_dir/results.tsv"
sum_discovered_total=0
total_ran=0
total_passed=0
total_other=0
total_failed=0
total_crashed=0
borrow_ran=0
borrow_strict=0
borrow_lax=0
pass_rp_ran=0
pass_rp_passed=0
pass_cb_ran=0
pass_cb_passed=0

case "$mode" in
    borrowck)
        run_suite "borrowck"
        ;;
    run-pass)
        run_suite "pass"
        ;;
    all)
        run_suite "borrowck"
        run_suite "pass"
        ;;
esac

cp "$tmp/failures.tsv" "$receipt_dir/failures.tsv"
if [ -n "${HASTE_UI_TSV:-}" ]; then
    cp "$tmp/failures.tsv" "$HASTE_UI_TSV"
fi
report | tee "$receipt_dir/summary.md"
TMP_REAL=$(cd "$tmp" && pwd -P) TMP_GIVEN=$tmp perl -pi -e 's/\Q$ENV{TMP_REAL}\E|\Q$ENV{TMP_GIVEN}\E/\$TMP/g' "$receipt_dir"/*.tsv "$receipt_dir"/*.md

[ "$((total_other + total_failed + total_crashed))" -eq 0 ]
