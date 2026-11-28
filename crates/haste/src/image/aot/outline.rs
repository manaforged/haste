mod arm64;

use anyhow::Result;
use haste_codegen::{Arch, RelocKind, StencilReloc};
use rustc_hash::FxHashMap as HashMap;

use crate::aot::{Executable, Symbol};
use crate::lower::SymbolSource;

use super::AotCode;

#[derive(Clone, PartialEq, Eq, Hash)]
struct StubKey {
    needs_align: bool,
    body: Vec<u8>,
    relocs: Vec<(u32, RelocKind, Symbol)>,
}

struct ColdBlock {
    je_at: usize,
    je_short: bool,
    je_end: usize,
    start: usize,
    end: usize,
    needs_align: bool,
    body_start: usize,
    body_end: usize,
    body_relocs: Vec<StencilReloc>,
}

pub(super) struct Outlined {
    pub(super) bytes: Vec<u8>,
    pub(super) relocs: Vec<StencilReloc>,
    pub(super) stub_calls: Vec<(u32, u32)>,
}

pub(super) struct ColdOutliner {
    stubs: HashMap<StubKey, u32>,
}

impl ColdOutliner {
    pub(super) fn new() -> Self {
        Self {
            stubs: HashMap::default(),
        }
    }

    pub(super) fn try_outline(
        &mut self,
        arch: Arch,
        code: &AotCode,
        relocs: &[SymbolSource],
        translate: &dyn Fn(&StencilReloc, &[SymbolSource]) -> Result<Option<Symbol>>,
        exe: &mut Executable,
    ) -> Result<Option<Outlined>> {
        if arch == Arch::Arm64 {
            return arm64::try_outline_arm64(&mut self.stubs, code, relocs, translate, exe);
        }
        if arch != Arch::X64 || code.bytes().len() < 32 {
            return Ok(None);
        }
        let bytes = code.bytes();
        let mut cands = collect_candidates(bytes, code.relocs());
        if cands.is_empty() {
            return Ok(None);
        }
        cands.sort_unstable_by_key(|c| c.start);
        cands.dedup_by_key(|c| c.start);
        let tail = select_contiguous_tail(&cands, bytes.len(), code);
        if tail.is_empty() {
            return Ok(None);
        }
        let tail_start = tail[0].start;
        if !all_relocs_inside_tail_are_body(code.relocs(), tail_start, tail) {
            return Ok(None);
        }

        let mut out = bytes[..tail_start].to_vec();
        let mut stub_calls = Vec::with_capacity(tail.len());
        for blk in tail {
            let new_start = out.len();
            if blk.je_short {
                let disp = i8::try_from(new_start as isize - blk.je_end as isize).ok();
                let Some(d) = disp else {
                    return Ok(None);
                };
                out[blk.je_at + 1] = d as u8;
            } else {
                let disp = (new_start as isize - blk.je_end as isize) as i32;
                out[blk.je_at + 2..blk.je_at + 6].copy_from_slice(&disp.to_le_bytes());
            }
            let Some(stub_off) = self.intern_stub(blk, bytes, relocs, translate, exe)? else {
                return Ok(None);
            };
            out.push(0xE8);
            let call_rel = out.len() as u32;
            out.extend_from_slice(&0i32.to_le_bytes());
            stub_calls.push((call_rel, stub_off));
            let short_disp = blk.je_end as isize - (out.len() as isize + 2);
            if let Ok(d) = i8::try_from(short_disp) {
                out.extend_from_slice(&[0xEB, d as u8]);
            } else {
                let near_disp = (blk.je_end as isize - (out.len() as isize + 5)) as i32;
                out.push(0xE9);
                out.extend_from_slice(&near_disp.to_le_bytes());
            }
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

    fn intern_stub(
        &mut self,
        blk: &ColdBlock,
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
            needs_align: blk.needs_align,
            body: bytes[blk.body_start..blk.body_end].to_vec(),
            relocs: key_relocs,
        };
        if let Some(&off) = self.stubs.get(&key) {
            return Ok(Some(off));
        }
        let mut stub = Vec::with_capacity(32 + key.body.len());
        stub.extend_from_slice(&[
            0x51, 0x52, 0x56, 0x57, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53,
        ]);
        if key.needs_align {
            stub.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]);
        }
        let body_at = stub.len() as u32;
        stub.extend_from_slice(&key.body);
        if key.needs_align {
            stub.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]);
        }
        stub.extend_from_slice(&[
            0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5F, 0x5E, 0x5A, 0x59, 0xC3,
        ]);
        let off = exe.function(&stub, 4, &[], &[]);
        for &(rel_off, kind, ref sym) in &key.relocs {
            exe.patch(off + body_at + rel_off, kind, sym.clone());
        }
        self.stubs.insert(key, off);
        Ok(Some(off))
    }
}

fn parse_pushes(bytes: &[u8], mut pos: usize) -> (Vec<u8>, usize) {
    let mut regs = Vec::new();
    while pos < bytes.len() && regs.len() < 9 {
        let b = bytes[pos];
        if matches!(b, 0x50..=0x52 | 0x56 | 0x57) {
            regs.push(b - 0x50);
            pos += 1;
        } else if b == 0x41 && pos + 1 < bytes.len() && (0x50..=0x53).contains(&bytes[pos + 1]) {
            regs.push(8 + (bytes[pos + 1] - 0x50));
            pos += 2;
        } else {
            break;
        }
    }
    (regs, pos)
}

fn match_pops(bytes: &[u8], mut pos: usize, regs: &[u8]) -> Option<usize> {
    for &r in regs.iter().rev() {
        if r < 8 {
            if bytes.get(pos).copied() != Some(0x58 + r) {
                return None;
            }
            pos += 1;
        } else {
            if bytes.get(pos..pos + 2) != Some(&[0x41, 0x58 + (r - 8)]) {
                return None;
            }
            pos += 2;
        }
    }
    Some(pos)
}

fn parse_cold_block(
    bytes: &[u8],
    relocs: &[StencilReloc],
    je_at: usize,
    je_short: bool,
    je_end: usize,
    start: usize,
) -> Option<ColdBlock> {
    let (regs, mut pos) = parse_pushes(bytes, start);
    if regs.is_empty() {
        return None;
    }
    let has_sub = bytes.get(pos..pos + 4) == Some(&[0x48, 0x83, 0xEC, 0x08]);
    if has_sub {
        pos += 4;
    }
    let body_start = pos;
    let call_reloc = relocs.iter().find(|r| {
        (r.offset as usize) > body_start
            && r.kind == RelocKind::PcRel32
            && bytes.get(r.offset as usize - 1) == Some(&0xE8)
    })?;
    let body_end = call_reloc.offset as usize + 4;
    if body_end - body_start > 40 {
        return None;
    }
    let mut after = body_end;
    if has_sub {
        if bytes.get(after..after + 4) != Some(&[0x48, 0x83, 0xC4, 0x08]) {
            return None;
        }
        after += 4;
    }
    after = match_pops(bytes, after, &regs)?;
    let end = match bytes.get(after).copied()? {
        0xEB => {
            let d = bytes.get(after + 1).copied()? as i8;
            if (after as isize + 2 + d as isize) != je_end as isize {
                return None;
            }
            after + 2
        }
        0xE9 => {
            let raw: [u8; 4] = bytes.get(after + 1..after + 5)?.try_into().ok()?;
            let d = i32::from_le_bytes(raw);
            if (after as isize + 5 + d as isize) != je_end as isize {
                return None;
            }
            after + 5
        }
        _ => return None,
    };
    if end - start <= 10 || !is_pure_body(&bytes[body_start..body_end]) {
        return None;
    }
    let body_relocs: Vec<StencilReloc> = relocs
        .iter()
        .copied()
        .filter(|r| (r.offset as usize) >= body_start && (r.offset as usize) < body_end)
        .collect();
    let base_unaligned = has_sub ^ (regs.len() % 2 == 1);
    Some(ColdBlock {
        je_at,
        je_short,
        je_end,
        start,
        end,
        needs_align: !base_unaligned,
        body_start,
        body_end,
        body_relocs,
    })
}

fn is_pure_body(body: &[u8]) -> bool {
    let mut i = 0;
    while i < body.len() {
        let b = body[i];
        if b == 0x33 && i + 2 <= body.len() && matches!(body[i + 1], 0xFF | 0xF6 | 0xD2) {
            i += 2;
        } else if b == 0x31 && i + 2 <= body.len() && matches!(body[i + 1], 0xFF | 0xF6 | 0xD2) {
            i += 2;
        } else if matches!(b, 0xBA | 0xBE | 0xBF) && i + 5 <= body.len() {
            i += 5;
        } else if b == 0x48 && i + 10 <= body.len() && matches!(body[i + 1], 0xBA | 0xBE | 0xBF) {
            i += 10;
        } else if b == 0x48
            && i + 7 <= body.len()
            && matches!(body[i + 1], 0x8B | 0x8D)
            && matches!(body[i + 2], 0x15 | 0x35 | 0x3D)
        {
            i += 7;
        } else if b == 0x48
            && i + 7 <= body.len()
            && body[i + 1] == 0xC7
            && matches!(body[i + 2], 0xC2 | 0xC6 | 0xC7)
        {
            i += 7;
        } else if b == 0xE8 && i + 5 == body.len() {
            i += 5;
        } else {
            return false;
        }
    }
    true
}

fn collect_candidates(bytes: &[u8], relocs: &[StencilReloc]) -> Vec<ColdBlock> {
    let mut cands = Vec::new();
    for r in relocs {
        if r.kind != RelocKind::ThreadOff32 {
            continue;
        }
        let after = r.offset as usize + 4;
        if bytes.get(after..after + 3) != Some(&[0x48, 0x85, 0xC0]) {
            continue;
        }
        let je_at = after + 3;
        let (je_short, je_end, target) = if bytes.get(je_at..je_at + 2) == Some(&[0x0F, 0x84]) {
            let Some(raw) = bytes.get(je_at + 2..je_at + 6) else {
                continue;
            };
            let d = i32::from_le_bytes(raw.try_into().unwrap());
            let je_end = je_at + 6;
            (false, je_end, je_end as isize + d as isize)
        } else if bytes.get(je_at).copied() == Some(0x74) {
            let Some(&raw) = bytes.get(je_at + 1) else {
                continue;
            };
            let je_end = je_at + 2;
            (true, je_end, je_end as isize + raw as i8 as isize)
        } else {
            continue;
        };
        if target < je_end as isize || target as usize >= bytes.len() {
            continue;
        }
        if let Some(blk) = parse_cold_block(bytes, relocs, je_at, je_short, je_end, target as usize)
        {
            cands.push(blk);
        }
    }
    cands
}

fn select_contiguous_tail<'a>(
    cands: &'a [ColdBlock],
    code_len: usize,
    code: &AotCode,
) -> &'a [ColdBlock] {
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
    if tail.iter().any(|b| b.je_end > tail_start) {
        return &[];
    }
    tail
}

fn all_relocs_inside_tail_are_body(
    relocs: &[StencilReloc],
    tail_start: usize,
    tail: &[ColdBlock],
) -> bool {
    relocs.iter().all(|r| {
        let off = r.offset as usize;
        off < tail_start || tail.iter().any(|b| off >= b.body_start && off < b.body_end)
    })
}

pub(super) enum PendingRelocs<'a> {
    Code(&'a std::sync::Arc<AotCode>),
    Owned(Vec<StencilReloc>),
}

impl PendingRelocs<'_> {
    pub(super) fn as_slice(&self) -> &[StencilReloc] {
        match self {
            Self::Code(c) => c.relocs(),
            Self::Owned(v) => v,
        }
    }
}

pub(super) fn translate_cold(
    reloc: &StencilReloc,
    relocs: &[SymbolSource],
    state: &super::AotState,
    translate_sym: &dyn Fn(&SymbolSource) -> Result<Symbol>,
) -> Result<Option<Symbol>> {
    if let Some(rt) = reloc.as_runtime() {
        return Ok(Some(Symbol::Runtime(rt)));
    }
    if matches!(reloc.kind, RelocKind::Arm64Call26 | RelocKind::PcRel32)
        && let SymbolSource::Slot(callee_idx) = relocs[reloc.symbol as usize]
    {
        if state
            .functions
            .get(callee_idx)
            .and_then(Option::as_ref)
            .is_some()
        {
            return Ok(None);
        }
        return Ok(Some(super::icf::foreign_sym(
            &state.foreign_fns,
            callee_idx,
        )));
    }
    translate_sym(&relocs[reloc.symbol as usize]).map(Some)
}
