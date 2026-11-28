use super::dom::clobbers_loc;
use super::pack::pred_chain;
use crate::cfg::Cfg;
use crate::ir::{Binary, Block, Function, Inst, Op, StackSlot, Type, Value};
use crate::mem::{MemLoc, Provenance, may_alias};

const MIN_PIECES: usize = 2;
const MIN_BYTES: u32 = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Base {
    Addr(Value),
    Slot(StackSlot),
}

#[derive(Clone, Copy)]
struct Piece {
    at: usize,
    off: i64,
    bytes: u32,
    load: Inst,
}

struct Run {
    dst: Base,
    src: Base,
    delta: i64,
    pieces: Vec<Piece>,
}

/// Regroups field copies into moves when some block stores enough loaded values to be worth it.
pub(super) fn run(func: &mut Function, prov: Option<&Provenance>) -> bool {
    if !func.blocks.iter().any(|b| {
        b.insts
            .iter()
            .filter(|&&i| matches!(func.insts[i.index()].op, Op::Store(..) | Op::StackStore(..)))
            .count()
            >= MIN_PIECES
    }) {
        return false;
    }
    let defs = defs(func);
    if !worth(func, &defs) {
        return false;
    }
    let cfg = func.cfg();
    match prov {
        Some(existing) => regroup(func, existing, &cfg, &defs),
        None => regroup(func, &Provenance::new(func, &cfg), &cfg, &defs),
    }
}

fn worth(func: &Function, defs: &[Option<Inst>]) -> bool {
    func.blocks.iter().any(|block| {
        block
            .insts
            .iter()
            .filter(|inst| loaded_store(func, defs, **inst).is_some())
            .count()
            >= MIN_PIECES
    })
}

fn defs(func: &Function) -> Vec<Option<Inst>> {
    let mut defs = vec![None; func.types.len()];
    for &inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if let Some(res) = func.insts[inst.index()].result {
            defs[res.index()] = Some(inst);
        }
    }
    defs
}

/// Turns each run of stores that copy loaded fields from one base to the same offsets of another, together one contiguous span, back into one move.
fn regroup(func: &mut Function, prov: &Provenance, cfg: &Cfg, defs: &[Option<Inst>]) -> bool {
    let mut changed = false;
    let mut fresh_prov: Option<Provenance> = None;
    for index in 0..func.blocks.len() {
        if !cfg.reachable.get(index).copied().unwrap_or(false) {
            continue;
        }
        let chain = pred_chain(cfg, Block(index as u32));
        while let Some(run) = find(func, fresh_prov.as_ref().unwrap_or(prov), &chain, defs) {
            apply(func, Block(index as u32), run);
            fresh_prov = Some(Provenance::new(func, cfg));
            changed = true;
        }
    }
    changed
}

fn loaded_store(
    func: &Function,
    defs: &[Option<Inst>],
    inst: Inst,
) -> Option<(Base, i64, Base, i64, u32, Inst)> {
    let (value, dst, off) = match func.insts[inst.index()].op {
        Op::Store(value, dst, off) => (value, Base::Addr(dst), i64::from(off)),
        Op::StackStore(value, slot, off) => (value, Base::Slot(slot), i64::from(off)),
        _ => return None,
    };
    let load = defs.get(value.index()).copied().flatten()?;
    let (src, src_off) = match func.insts[load.index()].op {
        Op::Load(src, src_off) => (Base::Addr(src), i64::from(src_off)),
        Op::StackLoad(slot, src_off) => (Base::Slot(slot), i64::from(src_off)),
        _ => return None,
    };
    Some((dst, off, src, src_off, func.ty(value).bytes(), load))
}

fn in_chain(func: &Function, chain: &[Block], load: Inst) -> bool {
    chain
        .iter()
        .any(|block| func.blocks[block.index()].insts.contains(&load))
}

fn find(func: &Function, prov: &Provenance, chain: &[Block], defs: &[Option<Inst>]) -> Option<Run> {
    let block = *chain.last()?;
    let mut run: Option<Run> = None;
    for (at, inst) in func.blocks[block.index()].insts.iter().enumerate() {
        if let Some((dst, off, src, src_off, bytes, load)) =
            loaded_store(func, defs, *inst).filter(|&(.., load)| in_chain(func, chain, load))
        {
            let piece = Piece {
                at,
                off,
                bytes,
                load,
            };
            match run.as_mut() {
                Some(open) if open.dst == dst && open.src == src && open.delta == src_off - off => {
                    open.pieces.push(piece)
                }
                _ => {
                    if let Some(done) = run.take().filter(|done| valid(func, prov, chain, done)) {
                        return Some(done);
                    }
                    run = Some(Run {
                        dst,
                        src,
                        delta: src_off - off,
                        pieces: vec![piece],
                    });
                }
            }
            continue;
        }
        let op = &func.insts[inst.index()].op;
        if !(op.is_speculable() || matches!(op, Op::Load(..) | Op::StackLoad(..))) {
            if let Some(done) = run.take().filter(|done| valid(func, prov, chain, done)) {
                return Some(done);
            }
        }
    }
    run.filter(|done| valid(func, prov, chain, done))
}

fn span(run: &Run) -> Option<(i64, u32)> {
    let mut pieces = run.pieces.clone();
    pieces.sort_by_key(|piece| piece.off);
    let lo = pieces.first()?.off;
    let mut end = lo;
    for piece in &pieces {
        if piece.off != end {
            return None;
        }
        end += i64::from(piece.bytes);
    }
    u32::try_from(end - lo).ok().map(|bytes| (lo, bytes))
}

fn base_loc(prov: &Provenance, base: Base, off: i64, bytes: u32) -> MemLoc {
    match base {
        Base::Addr(addr) => prov.loc(addr, off, bytes),
        Base::Slot(slot) => MemLoc::slot(slot, off, bytes),
    }
}

fn slot_off_ok(base: Base, off: i64) -> bool {
    match base {
        Base::Addr(_) => true,
        Base::Slot(_) => i32::try_from(off).is_ok(),
    }
}

fn valid(func: &Function, prov: &Provenance, chain: &[Block], run: &Run) -> bool {
    if run.pieces.len() < MIN_PIECES {
        return false;
    }
    let Some((lo, bytes)) =
        span(run).filter(|(_, bytes)| (MIN_BYTES..=crate::copy::MOVE_INLINE).contains(bytes))
    else {
        return false;
    };
    let src_lo = lo + run.delta;
    if !slot_off_ok(run.dst, lo) || !slot_off_ok(run.src, src_lo) {
        return false;
    }
    let dst = base_loc(prov, run.dst, lo, bytes);
    let src = base_loc(prov, run.src, src_lo, bytes);
    if may_alias(dst, src, prov) {
        return false;
    }
    let last = chain.len() - 1;
    let first = run.pieces.first().map_or(0, |piece| piece.at);
    let end = run.pieces.last().map_or(0, |piece| piece.at);
    let reads_dst = func.blocks[chain[last].index()].insts[first..end]
        .iter()
        .any(|inst| match func.insts[inst.index()].op {
            Op::Load(addr, off) => func.insts[inst.index()].result.is_some_and(|value| {
                may_alias(
                    prov.loc(addr, i64::from(off), func.ty(value).bytes()),
                    dst,
                    prov,
                )
            }),
            Op::StackLoad(slot, off) => func.insts[inst.index()].result.is_some_and(|value| {
                may_alias(
                    MemLoc::slot(slot, i64::from(off), func.ty(value).bytes()),
                    dst,
                    prov,
                )
            }),
            _ => false,
        });
    !reads_dst
        && run
            .pieces
            .iter()
            .all(|piece| unclobbered(func, prov, chain, piece.load, end, src))
}

fn unclobbered(
    func: &Function,
    prov: &Provenance,
    chain: &[Block],
    load: Inst,
    end: usize,
    src: MemLoc,
) -> bool {
    let Some((from, pos)) = chain.iter().enumerate().find_map(|(index, block)| {
        func.blocks[block.index()]
            .insts
            .iter()
            .position(|inst| *inst == load)
            .map(|pos| (index, pos))
    }) else {
        return false;
    };
    let last = chain.len() - 1;
    (from..=last).all(|index| {
        let insts = &func.blocks[chain[index].index()].insts;
        let lo = if index == from { pos + 1 } else { 0 };
        let hi = if index == last { end } else { insts.len() };
        lo >= hi
            || !insts[lo..hi]
                .iter()
                .any(|inst| clobbers_loc(func, (&func.insts[inst.index()].op, None), src, prov))
    })
}

fn apply(func: &mut Function, block: Block, run: Run) {
    let Some((lo, bytes)) = span(&run) else {
        return;
    };
    let end = run.pieces.last().map_or(0, |piece| piece.at);
    let mut added = Vec::new();
    let dst = offset(func, &mut added, run.dst, lo);
    let src = offset(func, &mut added, run.src, lo + run.delta);
    let last = func.blocks[block.index()].insts[end];
    func.insts[last.index()].op = Op::Move(dst, src, bytes);
    let stores: Vec<usize> = run
        .pieces
        .iter()
        .map(|piece| piece.at)
        .filter(|at| *at != end)
        .collect();
    let insts = &mut func.blocks[block.index()].insts;
    let mut kept: Vec<Inst> = insts
        .iter()
        .enumerate()
        .filter(|(at, _)| !stores.contains(at))
        .map(|(_, inst)| *inst)
        .collect();
    let at = kept
        .iter()
        .position(|inst| *inst == last)
        .unwrap_or(kept.len());
    kept.splice(at..at, added);
    *insts = kept;
}

fn offset(func: &mut Function, added: &mut Vec<Inst>, base: Base, off: i64) -> Value {
    match base {
        Base::Addr(base) => {
            if off == 0 {
                return base;
            }
            let imm = func.value(Type::I64);
            added.push(func.add(Op::Const(off), Some(imm)));
            let sum = func.value(Type::I64);
            added.push(func.add(Op::Binary(Binary::Iadd, base, imm), Some(sum)));
            sum
        }
        Base::Slot(slot) => {
            let addr = func.value(Type::I64);
            added.push(func.add(Op::StackAddr(slot, off as i32), Some(addr)));
            addr
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::builder::FunctionBuilder;
    use crate::ir::{AbiParam, CallConv, Op, Signature, Type};
    use crate::{Target, verify};

    #[test]
    fn regroup_ignores_out_of_chain_load_and_regroups_in_block_tail() {
        let mut sig = Signature::new(CallConv::Internal);
        sig.params.push(AbiParam::new(Type::I64));
        sig.params.push(AbiParam::new(Type::I8));
        let mut func = crate::ir::Function::new(sig);
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        let left = b.create_block();
        let right = b.create_block();
        let join = b.create_block();
        let dst = b.append_block_param(entry, Type::I64);
        let cond = b.append_block_param(entry, Type::I8);
        b.switch_to_block(entry);
        let src = b.create_stack_slot(32, 8);
        let tag = b.ins().stack_load(Type::I8, src, 0);
        b.ins().brif(cond, left, &[], right, &[]);
        b.switch_to_block(left);
        b.ins().jump(join, &[]);
        b.switch_to_block(right);
        b.ins().jump(join, &[]);
        b.switch_to_block(join);
        b.ins().store(tag, dst, 0);
        for off in [8_i32, 16, 24] {
            let v = b.ins().stack_load(Type::I64, src, off);
            b.ins().store(v, dst, off);
        }
        b.ins().return_(&[]);
        func.entry = Some(entry);

        assert!(crate::loads::run_regroup(&mut func));
        assert!(
            func.blocks[join.index()]
                .insts
                .iter()
                .any(|&i| matches!(func.insts[i.index()].op, Op::Move(_, _, 24)))
        );
        verify::verify(&func, &Target::host()).unwrap();
    }
}
