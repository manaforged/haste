use super::super::{Buf, Executable, Plan, Symbol};

fn write_bind_dylib(bind: &mut Buf, ordinal: Option<usize>) {
    match ordinal {
        Some(ord) if ord <= 15 => bind.u8(0x10 | ord as u8),
        Some(ord) => {
            bind.u8(0x20);
            bind.uleb(ord as u64);
        }
        None => bind.u8(0x3E),
    }
}

fn emit_rebase_gap(rebase: &mut Buf, cur: &mut u64, target: u64) {
    if target < *cur {
        rebase.u8(0x22);
        rebase.uleb(target);
        *cur = target;
    } else if target > *cur {
        let d = target - *cur;
        if d.is_multiple_of(8) && d / 8 <= 15 {
            rebase.u8(0x40 | (d / 8) as u8);
        } else {
            rebase.u8(0x30);
            rebase.uleb(d);
        }
        *cur = target;
    }
}

fn encode_rebase(ptrs: &[u64]) -> Vec<u8> {
    if ptrs.is_empty() {
        return Vec::new();
    }
    let mut rebase = Buf::new();
    rebase.u8(0x11);
    rebase.u8(0x22);
    rebase.uleb(ptrs[0]);
    let (mut i, mut cur) = (0usize, ptrs[0]);
    while i < ptrs.len() {
        emit_rebase_gap(&mut rebase, &mut cur, ptrs[i]);
        let mut run = 1;
        while i + run < ptrs.len() && ptrs[i + run] == cur + (run as u64) * 8 {
            run += 1;
        }
        if run > 1 {
            if run <= 15 {
                rebase.u8(0x50 | run as u8);
            } else {
                rebase.u8(0x60);
                rebase.uleb(run as u64);
            }
            cur += (run as u64) * 8;
            i += run;
        } else if i + 1 < ptrs.len() && ptrs[i + 1] > cur + 8 {
            let stride = ptrs[i + 1] - cur;
            let skip = stride - 8;
            let mut n = 2;
            while i + n < ptrs.len() && ptrs[i + n] == cur + (n as u64) * stride {
                n += 1;
            }
            let emit = if i + n < ptrs.len() && ptrs[i + n] < cur + (n as u64) * stride {
                n - 1
            } else {
                n
            };
            if emit >= 3 {
                rebase.u8(0x80);
                rebase.uleb(emit as u64);
                rebase.uleb(skip);
                cur += (emit as u64) * stride;
                i += emit;
            } else {
                rebase.u8(0x70);
                rebase.uleb(skip);
                cur += stride;
                i += 1;
            }
        } else {
            rebase.u8(0x51);
            cur += 8;
            i += 1;
        }
    }
    rebase.u8(0);
    rebase.0
}

pub(super) fn build_dyld_info(
    exe: &Executable,
    plan: &Plan<'_>,
    data_in_seg: u64,
    rodata_in_seg: u64,
    tlv_in_seg: Option<u64>,
    ordinals: &[Option<usize>],
) -> (Vec<u8>, Vec<u8>) {
    let mut ptrs: Vec<u64> = exe
        .pointers
        .iter()
        .filter(|p| !matches!(p.symbol, Symbol::Word(_)))
        .map(|p| if p.in_rodata { rodata_in_seg } else { data_in_seg } + u64::from(p.offset))
        .collect();
    ptrs.sort_unstable();
    ptrs.dedup();
    let rebase = encode_rebase(&ptrs);
    let mut bind = Buf::new();
    if !plan.imports.is_empty() || tlv_in_seg.is_some() {
        bind.u8(0x51);
        if !plan.imports.is_empty() {
            bind.u8(0x72);
            bind.uleb(0);
        }
        let mut cur_ord: Option<Option<usize>> = None;
        for (i, imp) in plan.imports.iter().enumerate() {
            let target_ord = ordinals.get(i).copied().flatten();
            if cur_ord != Some(target_ord) {
                write_bind_dylib(&mut bind, target_ord);
                cur_ord = Some(target_ord);
            }
            bind.u8(0x40);
            bind.bytes(exe.target.symbol_prefix.as_bytes());
            bind.bytes(imp.name.as_bytes());
            bind.u8(0);
            bind.u8(0x90);
        }
        if let Some(off) = tlv_in_seg {
            bind.u8(0x11);
            bind.u8(0x40);
            bind.bytes(exe.target.symbol_prefix.as_bytes());
            bind.bytes(b"_tlv_bootstrap");
            bind.u8(0);
            bind.u8(0x72);
            bind.uleb(off);
            bind.u8(0x90);
        }
        bind.u8(0);
    }
    (rebase, bind.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use haste_codegen::Target;
    use haste_codegen::{RelocKind, RuntimeSymbol};

    fn read_uleb(data: &[u8], pos: &mut usize) -> u64 {
        let (mut val, mut shift) = (0u64, 0u32);
        loop {
            let b = data[*pos];
            *pos += 1;
            val |= u64::from(b & 0x7F) << shift;
            if b & 0x80 == 0 {
                return val;
            }
            shift += 7;
        }
    }

    fn decode_rebase(stream: &[u8]) -> Vec<u64> {
        let mut out = Vec::new();
        let (mut pos, mut off) = (0usize, 0u64);
        while pos < stream.len() {
            let op = stream[pos];
            pos += 1;
            let imm = u64::from(op & 0x0F);
            match op & 0xF0 {
                0x00 => break,
                0x10 => assert_eq!(imm, 1),
                0x20 => {
                    assert_eq!(imm, 2);
                    off = read_uleb(stream, &mut pos);
                }
                0x30 => off += read_uleb(stream, &mut pos),
                0x40 => off += imm * 8,
                0x50 => {
                    for _ in 0..imm {
                        out.push(off);
                        off += 8;
                    }
                }
                0x60 => {
                    let count = read_uleb(stream, &mut pos);
                    for _ in 0..count {
                        out.push(off);
                        off += 8;
                    }
                }
                0x70 => {
                    out.push(off);
                    off += 8 + read_uleb(stream, &mut pos);
                }
                0x80 => {
                    let count = read_uleb(stream, &mut pos);
                    let skip = read_uleb(stream, &mut pos);
                    for _ in 0..count {
                        out.push(off);
                        off += 8 + skip;
                    }
                }
                other => panic!("unexpected rebase opcode {other:#x}"),
            }
        }
        out
    }

    fn decode_bind(stream: &[u8]) -> Vec<(u64, String)> {
        let mut out = Vec::new();
        let (mut pos, mut off, mut name) = (0usize, 0u64, String::new());
        while pos < stream.len() {
            let op = stream[pos];
            pos += 1;
            match op & 0xF0 {
                0x00 => break,
                0x10 | 0x30 | 0x50 => {}
                0x20 => {
                    let _ = read_uleb(stream, &mut pos);
                }
                0x40 => {
                    let start = pos;
                    while stream[pos] != 0 {
                        pos += 1;
                    }
                    name = String::from_utf8(stream[start..pos].to_vec()).unwrap();
                    pos += 1;
                }
                0x70 => off = read_uleb(stream, &mut pos),
                0x90 => {
                    out.push((off, name.clone()));
                    off += 8;
                }
                other => panic!("unexpected bind opcode {other:#x}"),
            }
        }
        out
    }

    #[test]
    fn encode_rebase_round_trips_all_opcode_paths() {
        let mut ptrs = Vec::new();
        for k in 0..5 {
            ptrs.push(0x100 + k * 8);
        }
        for k in 0..20 {
            ptrs.push(0x160 + k * 8);
        }
        for k in 0..4 {
            ptrs.push(0x300 + k * 16);
        }
        ptrs.push(0x338);
        ptrs.push(0x360);
        ptrs.push(0x390);
        ptrs.push(0x800);
        ptrs.sort_unstable();
        ptrs.dedup();

        let encoded = encode_rebase(&ptrs);
        assert!(encoded.contains(&0x60));
        assert!(encoded.contains(&0x80));
        assert!(encoded.contains(&0x70));
        assert_eq!(decode_rebase(&encoded), ptrs);
    }

    #[test]
    fn build_dyld_info_handles_tlv_with_and_without_imports() {
        let target = Target::find("aarch64-apple-darwin").unwrap();
        let exe = Executable::new(target);
        let empty_plan = Plan::collect(&exe, &[]).unwrap();
        let (_, bind_tlv_only) = build_dyld_info(&exe, &empty_plan, 0, 0, Some(0x120), &[]);
        assert_eq!(
            decode_bind(&bind_tlv_only),
            vec![(0x120, "__tlv_bootstrap".to_owned())]
        );

        let mut exe_imp = Executable::new(target);
        exe_imp.text(&[0; 8]);
        exe_imp.patch(
            0,
            RelocKind::Arm64Call26,
            Symbol::Runtime(RuntimeSymbol::Malloc),
        );
        exe_imp.patch(
            4,
            RelocKind::Arm64Call26,
            Symbol::Runtime(RuntimeSymbol::Free),
        );
        let plan = Plan::collect(&exe_imp, &[]).unwrap();
        let ordinals = vec![Some(1); plan.imports.len()];
        let (_, bind_both) = build_dyld_info(&exe_imp, &plan, 0, 0, Some(0x200), &ordinals);
        let decoded = decode_bind(&bind_both);
        assert_eq!(decoded.len(), plan.imports.len() + 1);
        for (i, imp) in plan.imports.iter().enumerate() {
            assert_eq!(decoded[i], ((i * 8) as u64, format!("_{}", imp.name)));
        }
        assert_eq!(
            decoded.last().unwrap(),
            &(0x200, "__tlv_bootstrap".to_owned())
        );
    }
}
