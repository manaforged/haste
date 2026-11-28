use std::cmp::Reverse;
use std::sync::Arc;

use anyhow::{Context, Result};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

use crate::aot::{Executable, Symbol, UNWIND_FN_REC_BYTES, UNWIND_REC12_BYTES};
use crate::lower::{RodataTarget, SymbolSource};

use super::{AotCode, AotFn, AotReach, AotState};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum RodataRef {
    Rodata(u32),
    Fn(usize),
}

type RodataKey<'a> = (&'a [u8], Vec<(u32, RodataRef)>);

const NGRAM_BUCKET_CAP: usize = 16;
const SMALL_SCAN_LIMIT: usize = 65_536;

fn rodata_align(len: usize, has_relocs: bool) -> u32 {
    if len == 0 {
        return 16;
    }
    let natural = 1u32 << len.trailing_zeros().min(4);
    if has_relocs { natural.max(8) } else { natural }
}

fn push_ngram(ngrams: &mut HashMap<[u8; 4], Vec<u32>>, key: [u8; 4], pos: u32) {
    let bucket = ngrams.entry(key).or_default();
    if bucket.len() < NGRAM_BUCKET_CAP {
        bucket.push(pos);
    }
}

fn index_blob_ngrams(ngrams: &mut HashMap<[u8; 4], Vec<u32>>, base: u32, bytes: &[u8]) {
    if bytes.len() < 4 {
        return;
    }
    let last = bytes.len() - 4;
    if bytes.len() <= 4096 {
        for off in 0..=last {
            let key = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            push_ngram(ngrams, key, base + off as u32);
        }
        return;
    }
    for off in 0..512.min(last + 1) {
        let key = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
        push_ngram(ngrams, key, base + off as u32);
    }
    let tail_start = last.saturating_sub(511);
    for off in tail_start..=last {
        let key = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
        push_ngram(ngrams, key, base + off as u32);
    }
    let mut off = ((base as usize).next_multiple_of(16) - base as usize).min(last);
    let mut indexed = 0usize;
    while off <= last && indexed < 256 {
        let key = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
        push_ngram(ngrams, key, base + off as u32);
        off += 16;
        indexed += 1;
    }
}

fn find_small_substring(haystack: &[u8], needle: &[u8], align: u32) -> Option<u32> {
    if haystack.len() < needle.len() {
        return None;
    }
    let limit = haystack.len().min(SMALL_SCAN_LIMIT) - needle.len();
    let step = align as usize;
    let mut pos = 0usize;
    while pos <= limit {
        if &haystack[pos..pos + needle.len()] == needle {
            return Some(pos as u32);
        }
        pos += step;
    }
    None
}

fn find_indexed_substring(
    haystack: &[u8],
    needle: &[u8],
    align: u32,
    ngrams: &HashMap<[u8; 4], Vec<u32>>,
) -> Option<u32> {
    let key = [needle[0], needle[1], needle[2], needle[3]];
    let cands = ngrams.get(&key)?;
    for &pos in cands {
        if pos % align != 0 {
            continue;
        }
        let start = pos as usize;
        if haystack.get(start..start + needle.len()) == Some(needle) {
            return Some(pos);
        }
    }
    None
}

fn place_plain_rodata<'a>(
    state: &'a AotState,
    live: &AotReach,
    rodata_offs: &mut [Option<u32>],
    exe: &mut Executable,
) {
    let mut plain: Vec<usize> = live
        .rodata_order
        .iter()
        .copied()
        .filter(|&id| state.rodata.get(id).is_some_and(|(_, r)| r.is_empty()))
        .collect();
    plain.sort_unstable_by(|&a, &b| {
        let ba = state.rodata[a].0.as_slice();
        let bb = state.rodata[b].0.as_slice();
        bb.len().cmp(&ba.len()).then_with(|| ba.cmp(bb))
    });

    let mut exact: HashMap<&'a [u8], u32> = HashMap::default();
    let mut ngrams: HashMap<[u8; 4], Vec<u32>> = HashMap::default();
    for id in plain {
        let bytes = state.rodata[id].0.as_slice();
        if bytes.is_empty() {
            rodata_offs[id] = Some(0);
            continue;
        }
        if let Some(&hit) = exact.get(bytes) {
            rodata_offs[id] = Some(hit);
            continue;
        }
        let align = rodata_align(bytes.len(), false);
        let found = if bytes.len() < 4 {
            find_small_substring(exe.rodata_bytes(), bytes, align)
        } else {
            find_indexed_substring(exe.rodata_bytes(), bytes, align, &ngrams)
        };
        let off = if let Some(pos) = found {
            pos
        } else {
            let fresh = exe.rodata(bytes, align);
            index_blob_ngrams(&mut ngrams, fresh, bytes);
            fresh
        };
        exact.insert(bytes, off);
        rodata_offs[id] = Some(off);
    }
}

fn emit_rodata_relocs(
    base: u32,
    resolved: &[(u32, RodataRef)],
    exe: &mut Executable,
    fn_relocs: &mut Vec<(u32, usize)>,
) {
    for &(reloc_off, target) in resolved {
        match target {
            RodataRef::Rodata(child_off) => {
                exe.pointer(true, base + reloc_off, Symbol::Rodata(child_off))
            }
            RodataRef::Fn(fn_idx) => fn_relocs.push((base + reloc_off, fn_idx)),
        }
    }
}

fn place_rodata_node<'a>(
    id: usize,
    state: &'a AotState,
    rodata_offs: &mut [Option<u32>],
    visiting: &mut [bool],
    seen: &mut HashMap<RodataKey<'a>, u32>,
    fn_relocs: &mut Vec<(u32, usize)>,
    exe: &mut Executable,
) -> Result<u32> {
    if let Some(off) = rodata_offs[id] {
        return Ok(off);
    }
    let entry = state.rodata.get(id).context("missing rodata entry")?;
    let align = rodata_align(entry.0.len(), !entry.1.is_empty());
    if visiting[id] {
        let off = exe.rodata(&entry.0, align);
        rodata_offs[id] = Some(off);
        return Ok(off);
    }
    visiting[id] = true;
    let mut resolved = Vec::with_capacity(entry.1.len());
    for reloc in &entry.1 {
        let target = match reloc.target {
            RodataTarget::Rodata(child) => RodataRef::Rodata(place_rodata_node(
                child.0 as usize,
                state,
                rodata_offs,
                visiting,
                seen,
                fn_relocs,
                exe,
            )?),
            RodataTarget::Fn(fn_idx) => RodataRef::Fn(fn_idx),
        };
        resolved.push((reloc.offset, target));
    }
    visiting[id] = false;
    if let Some(off) = rodata_offs[id] {
        emit_rodata_relocs(off, &resolved, exe, fn_relocs);
        return Ok(off);
    }
    let off = match seen.entry((entry.0.as_slice(), resolved)) {
        std::collections::hash_map::Entry::Occupied(hit) => *hit.get(),
        std::collections::hash_map::Entry::Vacant(slot) => {
            let fresh = exe.rodata(&entry.0, align);
            emit_rodata_relocs(fresh, &slot.key().1, exe, fn_relocs);
            slot.insert(fresh);
            fresh
        }
    };
    rodata_offs[id] = Some(off);
    Ok(off)
}

pub(super) fn emit_rodata(
    state: &AotState,
    live: &AotReach,
    exe: &mut Executable,
) -> Result<(Vec<Option<u32>>, Vec<(u32, usize)>)> {
    let mut rodata_offs = vec![None; state.rodata.len()];
    place_plain_rodata(state, live, &mut rodata_offs, exe);
    let mut visiting = vec![false; state.rodata.len()];
    let mut seen: HashMap<RodataKey<'_>, u32> = HashMap::default();
    let mut fn_relocs = Vec::new();
    for &id in &live.rodata_order {
        place_rodata_node(
            id,
            state,
            &mut rodata_offs,
            &mut visiting,
            &mut seen,
            &mut fn_relocs,
            exe,
        )?;
    }
    Ok((rodata_offs, fn_relocs))
}

fn push_signed_off(buf: &mut Vec<u8>, off: i32) -> (bool, bool) {
    if let Ok(v) = i8::try_from(off) {
        buf.push(v as u8);
        (true, false)
    } else if let Ok(v) = i16::try_from(off) {
        buf.extend_from_slice(&v.to_le_bytes());
        (false, false)
    } else {
        buf.extend_from_slice(&off.to_le_bytes());
        (false, true)
    }
}

fn encode_drop_list(drops: &[(i32, i32, u32)], fn_index: &HashMap<u32, u32>) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + drops.len() * 6);
    if drops.len() < 254 {
        out.push(drops.len() as u8);
    } else if let Ok(v) = u16::try_from(drops.len()) {
        out.push(254);
        out.extend_from_slice(&v.to_le_bytes());
    } else {
        out.push(255);
        out.extend_from_slice(&(drops.len() as u32).to_le_bytes());
    }
    for &(local_off, flag_off, drop_word) in drops.iter().rev() {
        let arg = (drop_word & 3) as u8;
        let fn_off = drop_word & !3;
        let idx = fn_index[&fn_off];
        let tag_pos = out.len();
        out.push(arg);
        let (f_i8, f_i32) = push_signed_off(&mut out, flag_off);
        let (l_i8, l_i32) = push_signed_off(&mut out, local_off);
        let mut tag = arg;
        if l_i32 {
            tag |= 4;
        } else if l_i8 {
            tag |= 32;
        }
        if f_i32 {
            tag |= 8;
        } else if f_i8 {
            tag |= 64;
        }
        if idx < 256 {
            out.push(idx as u8);
        } else if idx < 65536 {
            tag |= 16;
            out.extend_from_slice(&(idx as u16).to_le_bytes());
        } else {
            tag |= 128;
            out.extend_from_slice(&idx.to_le_bytes());
        }
        out[tag_pos] = tag;
    }
    out
}

pub(super) fn emit_unwind_table(
    state: &AotState,
    live: &AotReach,
    (roots, canon): (&[usize], &[usize]),
    (fn_offs, fn_lens, dict_bodies): (&[Option<u32>], &[u32], &HashMap<usize, u32>),
    exe: &mut Executable,
) {
    let mut seen: HashSet<usize> = HashSet::default();
    let mut seen_dict: HashSet<usize> = HashSet::default();
    let mut fns: Vec<(u32, u32, u32, Vec<(i32, i32, u32)>)> = Vec::new();
    let mut sites: Vec<(u32, u32, u32)> = Vec::new();
    let push_fn = |base_off: u32,
                   code_len: u32,
                   code: &AotCode,
                   drops: Vec<(i32, i32, u32)>,
                   sites: &mut Vec<(u32, u32, u32)>,
                   fns: &mut Vec<(u32, u32, u32, Vec<(i32, i32, u32)>)>| {
        for s in code.sites() {
            sites.push((base_off + s.ret, base_off + s.handler, s.frame_offset));
        }
        if !drops.is_empty() || code.saved_regs() != 0 {
            fns.push((base_off, base_off + code_len, code.saved_regs(), drops));
        }
    };
    for &idx in &live.order {
        let leader = canon[roots[idx]];
        if !seen.insert(leader) {
            continue;
        }
        match &state.functions[leader] {
            Some(AotFn::Direct { code, relocs }) => {
                let Some(fn_start) = fn_offs.get(leader).copied().flatten() else {
                    continue;
                };
                let mut drops = Vec::with_capacity(code.unwind_drops().len());
                for d in code.unwind_drops() {
                    if let Some(&SymbolSource::Slot(callee_idx)) = relocs.get(d.drop_sym as usize)
                        && let Some(drop_off) = fn_offs.get(callee_idx).copied().flatten()
                    {
                        let arg = u32::from(d.arg.as_u8());
                        debug_assert_eq!(drop_off & 3, 0);
                        debug_assert!(arg < 4);
                        drops.push((d.local_off, d.flag_off, drop_off | arg));
                    }
                }
                let len = fn_lens
                    .get(leader)
                    .copied()
                    .filter(|&l| l != 0)
                    .unwrap_or(code.bytes().len() as u32);
                push_fn(fn_start, len, code, drops, &mut sites, &mut fns);
            }
            Some(AotFn::Dict { body, .. }) => {
                let ptr = Arc::as_ptr(body) as usize;
                if seen_dict.insert(ptr)
                    && let Some(&body_off) = dict_bodies.get(&ptr)
                {
                    push_fn(
                        body_off,
                        body.bytes().len() as u32,
                        body,
                        Vec::new(),
                        &mut sites,
                        &mut fns,
                    );
                }
            }
            _ => {}
        }
    }
    if fns.is_empty() && sites.is_empty() {
        return;
    }
    fns.sort_unstable_by_key(|&(start, _, _, _)| start);
    sites.sort_unstable_by_key(|&(ret, _, _)| ret);

    let mut fn_freq: HashMap<u32, u32> = HashMap::default();
    for (_, _, _, drops) in &fns {
        for &(_, _, drop_word) in drops {
            *fn_freq.entry(drop_word & !3).or_default() += 1;
        }
    }
    let mut drop_fns: Vec<(u32, u32)> = fn_freq.into_iter().collect();
    drop_fns.sort_unstable_by_key(|&(off, freq)| (Reverse(freq), off));
    let fn_index: HashMap<u32, u32> = drop_fns
        .iter()
        .enumerate()
        .map(|(i, &(off, _))| (off, i as u32))
        .collect();

    let mut drop_stream: Vec<u8> = vec![0];
    let mut drop_seen: HashMap<Vec<u8>, u32> = HashMap::default();
    let mut fn_recs: Vec<[u32; 4]> = Vec::with_capacity(fns.len());
    for (start, end, saved_regs, drops) in fns {
        let drop_off = if drops.is_empty() {
            0
        } else {
            let encoded = encode_drop_list(&drops, &fn_index);
            if let Some(&existing) = drop_seen.get(&encoded) {
                existing
            } else {
                let at = drop_stream.len() as u32;
                drop_stream.extend_from_slice(&encoded);
                drop_seen.insert(encoded, at);
                at
            }
        };
        fn_recs.push([start, end, saved_regs, drop_off]);
    }
    while drop_stream.len() % 4 != 0 {
        drop_stream.push(0);
    }

    let drop_fns_off = 32 + fn_recs.len() * UNWIND_FN_REC_BYTES + drop_stream.len();
    let sites_off = drop_fns_off + drop_fns.len() * 4;
    let mut buf = Vec::with_capacity(sites_off + sites.len() * UNWIND_REC12_BYTES);
    buf.extend_from_slice(&(fn_recs.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(sites.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(drop_fns_off as u64).to_le_bytes());
    buf.extend_from_slice(&(sites_off as u64).to_le_bytes());
    for rec in fn_recs {
        for word in rec {
            buf.extend_from_slice(&word.to_le_bytes());
        }
    }
    buf.extend_from_slice(&drop_stream);
    for (off, _) in drop_fns {
        buf.extend_from_slice(&off.to_le_bytes());
    }
    for (ret, handler, frame_offset) in sites {
        for word in [ret, handler, frame_offset] {
            buf.extend_from_slice(&word.to_le_bytes());
        }
    }
    exe.unwind_table_off = Some(exe.rodata(&buf, 8));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_drop_list_handles_small_u16_and_u32_counts() {
        let mut fn_index = HashMap::default();
        fn_index.insert(0x100u32, 0u32);
        let small = encode_drop_list(&[(-16, -8, 0x100)], &fn_index);
        assert_eq!(small[0], 1);
        let med_drops = vec![(-16, -8, 0x100); 300];
        let med = encode_drop_list(&med_drops, &fn_index);
        assert_eq!(med[0], 254);
        assert_eq!(u16::from_le_bytes([med[1], med[2]]), 300);
        let big_drops = vec![(-16, -8, 0x100); 70_000];
        let big = encode_drop_list(&big_drops, &fn_index);
        assert_eq!(big[0], 255);
        assert_eq!(u32::from_le_bytes([big[1], big[2], big[3], big[4]]), 70_000);
    }

    #[test]
    fn unwind_table_preserves_arm64_18bit_saved_regs_and_wide_fn_end() {
        let target = haste_codegen::Target::find("aarch64-apple-darwin")
            .or_else(|| haste_codegen::Target::find("x86_64-unknown-linux-gnu"))
            .expect("target");
        let mut exe = Executable::new(target);
        let saved_arm64 = 0x3_FFFF | haste_codegen::UNWIND_ABORT_BIT;
        let big_len = 0x0015_0000usize;
        let code = AotCode::from_code(
            &haste_codegen::Code::from_parts(
                vec![0u8; big_len],
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
            .with_saved_regs(saved_arm64),
        );
        let mut state = AotState::new(1).into_inner().expect("state");
        state.functions[0] = Some(AotFn::Direct {
            code,
            relocs: Vec::new(),
        });
        let mut live = AotReach::new(1, &[0]);
        live.order.push(0);
        emit_unwind_table(
            &state,
            &live,
            (&[0], &[0]),
            (&[Some(0x200)], &[big_len as u32], &HashMap::default()),
            &mut exe,
        );
        let off = exe.unwind_table_off.expect("unwind table") as usize;
        let ro = exe.rodata_bytes();
        let rec = &ro[off + 32..off + 32 + UNWIND_FN_REC_BYTES];
        assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 0x200);
        assert_eq!(
            u32::from_le_bytes(rec[4..8].try_into().unwrap()),
            0x200 + big_len as u32
        );
        assert_eq!(
            u32::from_le_bytes(rec[8..12].try_into().unwrap()),
            saved_arm64
        );
        assert_eq!(u32::from_le_bytes(rec[12..16].try_into().unwrap()), 0);
    }
}
