use anyhow::Result;
use haste_codegen::{RelocKind, StencilReloc};
use rustc_hash::FxHashMap as HashMap;

use crate::aot::{Executable, Symbol};
use crate::lower::SymbolSource;

use super::{AotCode, Outlined, StubKey};

const STUB_PROLOGUE: [u32; 8] = [
    0xD101_C3FF,
    0xA900_0BE1,
    0xA901_13E3,
    0xA902_1BE5,
    0xA903_23E7,
    0xA904_33EB,
    0xA905_3BED,
    0xA906_7BEF,
];

const STUB_EPILOGUE: [u32; 9] = [
    0xA940_0BE1,
    0xA941_13E3,
    0xA942_1BE5,
    0xA943_23E7,
    0xA944_33EB,
    0xA945_3BED,
    0xA946_7BEF,
    0x9101_C3FF,
    0xD65F_03C0,
];

struct Arm64ColdBlock {
    cbz_at: usize,
    cbz_end: usize,
    start: usize,
    end: usize,
    body_start: usize,
    body_end: usize,
    body_relocs: Vec<StencilReloc>,
}

fn read_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let raw: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(raw))
}

fn sext(val: u32, bits: u32) -> i32 {
    ((val << (32 - bits)) as i32) >> (32 - bits)
}

fn is_leaf_saved(reg: u32) -> bool {
    (1..=8).contains(&reg) || (11..=15).contains(&reg)
}

fn is_pure_body(body: &[u8]) -> bool {
    if body.len() < 4 || !body.len().is_multiple_of(4) {
        return false;
    }
    let last = body.len() - 4;
    if read_u32(body, last) != Some(0x9400_0000) {
        return false;
    }
    let mut pos = 0;
    while pos < last {
        let Some(w) = read_u32(body, pos) else {
            return false;
        };
        let rd = w & 0x1F;
        if rd > 2 {
            return false;
        }
        let ok = matches!(w & 0x7F80_0000, 0x5280_0000 | 0x7280_0000 | 0x1280_0000)
            || (w & 0x7F80_03E0) == 0x3200_03E0
            || (w & 0x9F00_0000) == 0x9000_0000
            || ((w & 0x7F00_0000) == 0x1100_0000 && ((w >> 5) & 0x1F) == rd);
        if !ok {
            return false;
        }
        pos += 4;
    }
    true
}

fn parse_cold_block(
    bytes: &[u8],
    relocs: &[StencilReloc],
    cbz_at: usize,
    cbz_end: usize,
    start: usize,
) -> Option<Arm64ColdBlock> {
    let mut pos = start;
    let first = read_u32(bytes, pos)?;
    let sub_word = if (first & 0xFFC0_03FF) == 0xD100_03FF {
        pos += 4;
        Some(first)
    } else {
        None
    };
    let mut stps = Vec::new();
    while let Some(w) = read_u32(bytes, pos) {
        if (w & 0xFFC0_03E0) == 0xA900_03E0 {
            let (r1, r2) = (w & 0x1F, (w >> 10) & 0x1F);
            if !is_leaf_saved(r1) || !is_leaf_saved(r2) {
                return None;
            }
            stps.push(w);
            pos += 4;
        } else {
            break;
        }
    }
    let str_word = if let Some(w) = read_u32(bytes, pos)
        && (w & 0xFFC0_03E0) == 0xF900_03E0
    {
        if !is_leaf_saved(w & 0x1F) {
            return None;
        }
        pos += 4;
        Some(w)
    } else {
        None
    };
    if sub_word.is_some() && stps.is_empty() && str_word.is_none() {
        return None;
    }
    let body_start = pos;
    let call_reloc = relocs.iter().find(|r| {
        (r.offset as usize) >= body_start
            && r.kind == RelocKind::Arm64Call26
            && read_u32(bytes, r.offset as usize) == Some(0x9400_0000)
    })?;
    let body_end = call_reloc.offset as usize + 4;
    if body_end - body_start > 48 || !is_pure_body(&bytes[body_start..body_end]) {
        return None;
    }
    let mut after = body_end;
    for &w in &stps {
        if read_u32(bytes, after)? != (w | 0x0040_0000) {
            return None;
        }
        after += 4;
    }
    if let Some(w) = str_word {
        if read_u32(bytes, after)? != (w | 0x0040_0000) {
            return None;
        }
        after += 4;
    }
    if let Some(w) = sub_word {
        if read_u32(bytes, after)? != (w & !0x4000_0000) {
            return None;
        }
        after += 4;
    }
    let br = read_u32(bytes, after)?;
    if (br & 0xFC00_0000) != 0x1400_0000 {
        return None;
    }
    let target = after as isize + sext(br & 0x03FF_FFFF, 26) as isize * 4;
    if target != cbz_end as isize {
        return None;
    }
    let end = after + 4;
    if end - start <= 8 {
        return None;
    }
    let body_relocs: Vec<StencilReloc> = relocs
        .iter()
        .copied()
        .filter(|r| (r.offset as usize) >= body_start && (r.offset as usize) < body_end)
        .collect();
    Some(Arm64ColdBlock {
        cbz_at,
        cbz_end,
        start,
        end,
        body_start,
        body_end,
        body_relocs,
    })
}

fn collect_candidates(bytes: &[u8], relocs: &[StencilReloc]) -> Vec<Arm64ColdBlock> {
    let mut cands = Vec::new();
    for r in relocs {
        if !matches!(r.kind, RelocKind::Arm64TlvCell | RelocKind::ThreadOff32) {
            continue;
        }
        let slot_off = if r.kind == RelocKind::Arm64TlvCell {
            r.offset as usize + 16
        } else {
            r.offset as usize
        };
        let Some(slot_w) = read_u32(bytes, slot_off) else {
            continue;
        };
        if (slot_w & 0xFFC0_03FF) != 0xF940_0000 {
            continue;
        }
        let cbz_at = slot_off + 4;
        let Some(cbz_w) = read_u32(bytes, cbz_at) else {
            continue;
        };
        if (cbz_w & 0xFF00_001F) != 0xB400_0000 {
            continue;
        }
        let cbz_end = cbz_at + 4;
        let target = cbz_at as isize + sext((cbz_w >> 5) & 0x7FFFF, 19) as isize * 4;
        if target < cbz_end as isize || target as usize >= bytes.len() {
            continue;
        }
        if let Some(blk) = parse_cold_block(bytes, relocs, cbz_at, cbz_end, target as usize) {
            cands.push(blk);
        }
    }
    cands
}

fn select_tail<'a>(
    cands: &'a [Arm64ColdBlock],
    code_len: usize,
    code: &AotCode,
) -> &'a [Arm64ColdBlock] {
    let Some(last) = cands.last() else {
        return &[];
    };
    if last.end != code_len {
        return &[];
    }
    let min_tail = code
        .sites()
        .iter()
        .map(|s| s.ret.max(s.handler) as usize)
        .chain(code.loops().iter().map(|l| l.end as usize))
        .max()
        .unwrap_or(0);
    let mut start_idx = cands.len() - 1;
    while start_idx > 0
        && cands[start_idx - 1].end == cands[start_idx].start
        && cands[start_idx - 1].start >= min_tail
    {
        start_idx -= 1;
    }
    if cands[start_idx].start < min_tail {
        return &[];
    }
    let tail = &cands[start_idx..];
    let tail_start = tail[0].start;
    if tail.iter().any(|b| b.cbz_end > tail_start) {
        return &[];
    }
    tail
}

fn intern_stub(
    stubs: &mut HashMap<StubKey, u32>,
    blk: &Arm64ColdBlock,
    bytes: &[u8],
    relocs: &[SymbolSource],
    translate: &dyn Fn(&StencilReloc, &[SymbolSource]) -> Result<Option<Symbol>>,
    exe: &mut Executable,
) -> Result<Option<u32>> {
    let mut key_relocs = Vec::with_capacity(blk.body_relocs.len());
    for r in &blk.body_relocs {
        let Some(sym) = translate(r, relocs)? else {
            return Ok(None);
        };
        key_relocs.push((r.offset - blk.body_start as u32, r.kind, sym));
    }
    let key = StubKey {
        needs_align: false,
        body: bytes[blk.body_start..blk.body_end].to_vec(),
        relocs: key_relocs,
    };
    if let Some(&off) = stubs.get(&key) {
        return Ok(Some(off));
    }
    let mut stub = Vec::with_capacity(68 + key.body.len());
    for w in STUB_PROLOGUE {
        stub.extend_from_slice(&w.to_le_bytes());
    }
    let body_at = stub.len() as u32;
    stub.extend_from_slice(&key.body);
    for w in STUB_EPILOGUE {
        stub.extend_from_slice(&w.to_le_bytes());
    }
    let off = exe.function(&stub, 4, &[], &[]);
    for &(rel_off, kind, ref sym) in &key.relocs {
        exe.patch(off + body_at + rel_off, kind, sym.clone());
    }
    stubs.insert(key, off);
    Ok(Some(off))
}

pub(super) fn try_outline_arm64(
    stubs: &mut HashMap<StubKey, u32>,
    code: &AotCode,
    relocs: &[SymbolSource],
    translate: &dyn Fn(&StencilReloc, &[SymbolSource]) -> Result<Option<Symbol>>,
    exe: &mut Executable,
) -> Result<Option<Outlined>> {
    let bytes = code.bytes();
    if bytes.len() < 32 {
        return Ok(None);
    }
    let mut cands = collect_candidates(bytes, code.relocs());
    if cands.is_empty() {
        return Ok(None);
    }
    cands.sort_unstable_by_key(|c| c.start);
    cands.dedup_by_key(|c| c.start);
    let tail = select_tail(&cands, bytes.len(), code);
    if tail.is_empty() {
        return Ok(None);
    }
    let tail_start = tail[0].start;
    if !code.relocs().iter().all(|r| {
        let off = r.offset as usize;
        off < tail_start || tail.iter().any(|b| off >= b.body_start && off < b.body_end)
    }) {
        return Ok(None);
    }
    let mut out = bytes[..tail_start].to_vec();
    let mut stub_calls = Vec::with_capacity(tail.len());
    for blk in tail {
        let new_start = out.len();
        let cbz_disp = (new_start as isize - blk.cbz_at as isize) / 4;
        if !(-(1 << 18)..(1 << 18)).contains(&cbz_disp) {
            return Ok(None);
        }
        let cbz_w = 0xB400_0000 | (((cbz_disp as u32) & 0x7FFFF) << 5);
        out[blk.cbz_at..blk.cbz_at + 4].copy_from_slice(&cbz_w.to_le_bytes());
        let Some(stub_off) = intern_stub(stubs, blk, bytes, relocs, translate, exe)? else {
            return Ok(None);
        };
        let call_rel = out.len() as u32;
        out.extend_from_slice(&0x9400_0000u32.to_le_bytes());
        stub_calls.push((call_rel, stub_off));
        let b_disp = (blk.cbz_end as isize - out.len() as isize) / 4;
        if !(-(1 << 25)..(1 << 25)).contains(&b_disp) {
            return Ok(None);
        }
        let b_w = 0x1400_0000 | ((b_disp as u32) & 0x03FF_FFFF);
        out.extend_from_slice(&b_w.to_le_bytes());
    }
    if out.len() >= bytes.len() {
        return Ok(None);
    }
    let kept_relocs = code
        .relocs()
        .iter()
        .copied()
        .filter(|r| (r.offset as usize) < tail_start)
        .collect();
    Ok(Some(Outlined {
        bytes: out,
        relocs: kept_relocs,
        stub_calls,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::aot::AotCode;
    use haste_codegen::Target;

    fn make_cold_fn(tlv_cell: bool) -> (AotCode, Vec<SymbolSource>) {
        let mut words: Vec<u32> = Vec::new();
        let reloc_off = if tlv_cell {
            let off = (words.len() * 4) as u32;
            words.extend_from_slice(&[0x9000_0000, 0x9100_0000, 0xF940_0010, 0xD63F_0200]);
            off
        } else {
            (words.len() * 4) as u32
        };
        words.push(0xF940_0000);
        let cbz_idx = words.len();
        words.push(0);
        let back_idx = words.len();
        words.push(0xD65F_03C0);
        let cold_idx = words.len();
        words.extend_from_slice(&[
            0xD100_83FF,
            0xA900_0BE1,
            0xA901_13E3,
            0xD280_0000,
            0xD280_0101,
            0xD280_0002,
        ]);
        let bl_off = (words.len() * 4) as u32;
        words.push(0x9400_0000);
        words.extend_from_slice(&[0xA940_0BE1, 0xA941_13E3, 0x9100_83FF]);
        let b_idx = words.len();
        let b_disp = back_idx as i32 - b_idx as i32;
        words.push(0x1400_0000 | ((b_disp as u32) & 0x03FF_FFFF));
        let cbz_disp = cold_idx as i32 - cbz_idx as i32;
        words[cbz_idx] = 0xB400_0000 | (((cbz_disp as u32) & 0x7FFFF) << 5);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let kind = if tlv_cell {
            RelocKind::Arm64TlvCell
        } else {
            RelocKind::ThreadOff32
        };
        let aot = (*AotCode::for_test(
            bytes,
            vec![
                StencilReloc {
                    offset: reloc_off,
                    symbol: 0,
                    kind,
                },
                StencilReloc {
                    offset: bl_off,
                    symbol: 1,
                    kind: RelocKind::Arm64Call26,
                },
            ],
        ))
        .clone();
        let srcs = vec![SymbolSource::Slot(0), SymbolSource::Slot(1)];
        (aot, srcs)
    }

    #[test]
    fn arm64_outlines_thread_off32_and_tlv_cell_and_dedups_stubs() {
        let target = Target::find("aarch64-apple-darwin").unwrap();
        let mut exe = Executable::new(target);
        let mut stubs = HashMap::default();
        let translate = |_r: &StencilReloc, _: &[SymbolSource]| -> Result<Option<Symbol>> {
            Ok(Some(Symbol::Runtime(haste_codegen::RuntimeSymbol::Malloc)))
        };

        let (code1, srcs1) = make_cold_fn(false);
        let out1 = try_outline_arm64(&mut stubs, &code1, &srcs1, &translate, &mut exe)
            .unwrap()
            .expect("ThreadOff32 cold block should outline");
        assert!(out1.bytes.len() < code1.bytes().len());
        assert_eq!(out1.stub_calls.len(), 1);
        let (call_rel1, stub_off1) = out1.stub_calls[0];
        assert_eq!(read_u32(&out1.bytes, call_rel1 as usize), Some(0x9400_0000));
        let cbz1 = read_u32(&out1.bytes, 4).unwrap();
        assert_eq!(4 + sext((cbz1 >> 5) & 0x7FFFF, 19) * 4, call_rel1 as i32);
        let b1 = read_u32(&out1.bytes, call_rel1 as usize + 4).unwrap();
        assert_eq!((call_rel1 as i32 + 4) + sext(b1 & 0x03FF_FFFF, 26) * 4, 8);

        let (code2, srcs2) = make_cold_fn(true);
        let out2 = try_outline_arm64(&mut stubs, &code2, &srcs2, &translate, &mut exe)
            .unwrap()
            .expect("Arm64TlvCell (+16) cold block should outline");
        assert!(out2.bytes.len() < code2.bytes().len());
        assert_eq!(out2.stub_calls.len(), 1);
        assert_eq!(out2.stub_calls[0].1, stub_off1);
        assert_eq!(stubs.len(), 1);
    }
}
