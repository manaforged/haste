use super::{has_bad_non_term, is_libcall_mem, remap_val};
use crate::cfg::{Cfg, Loop, Loops};
use crate::ir::{Block, BlockData, Function, Op, Value};

const MAX_BLOCKS: usize = 4;
const MAX_INSTS: usize = 16;
const FACTOR: usize = 3;

fn bad_op(op: &Op) -> bool {
    is_libcall_mem(op)
        || matches!(
            *op,
            Op::Trap
                | Op::Trapz(..)
                | Op::Store(..)
                | Op::VolatileStore(..)
                | Op::StackStore(..)
                | Op::Move(..)
                | Op::Return(..)
                | Op::BrTable(..)
        )
        || crate::mem::is_atomic_barrier(op)
}

fn is_innermost(loops: &Loops, each: &Loop) -> bool {
    each.body
        .iter()
        .zip(&loops.depths)
        .all(|(&in_body, &depth)| !in_body || depth <= each.depth)
}

fn has_escaping_defs(func: &Function, in_loop: &[bool], loop_defs: &[bool]) -> bool {
    for (b, block) in func.blocks.iter().enumerate() {
        if in_loop.get(b).copied().unwrap_or(false) {
            continue;
        }
        for &inst in &block.insts {
            let mut escapes = false;
            func.insts[inst.index()]
                .op
                .for_operands(|v| escapes |= loop_defs[v.index()]);
            if escapes {
                return true;
            }
        }
    }
    false
}

fn remap_target(
    target: Block,
    head: Block,
    blocks: &[Block],
    next_head: Block,
    copy_blks: &[Block],
) -> Block {
    if target == head {
        next_head
    } else if let Some(pos) = blocks.iter().position(|&b| b == target) {
        copy_blks[pos]
    } else {
        target
    }
}

fn has_load_driven_exit(func: &Function, each: &Loop, blocks: &[Block], loaded: &[bool]) -> bool {
    let (mut has_non_latch, mut has_latch) = (false, false);
    for &b in blocks {
        let exits = func
            .successors(b)
            .into_iter()
            .any(|s| !each.body.get(s.index()).copied().unwrap_or(false));
        if !exits {
            continue;
        }
        if each.latches.contains(&b) {
            has_latch = true;
        } else if let Some(&Op::Brif(cond, ..)) = func.last(b) {
            let load_cmp = func.blocks[b.index()].insts.iter().any(|&i| {
                let id = &func.insts[i.index()];
                id.result == Some(cond)
                    && matches!(id.op, Op::Icmp(_, a, rhs) if loaded[a.index()] || loaded[rhs.index()])
            });
            has_non_latch |= load_cmp;
        }
    }
    has_non_latch && has_latch
}

fn scan_blocks(func: &Function, cfg: &Cfg, each: &Loop, blocks: &[Block]) -> bool {
    let mut total_insts = 0usize;
    let mut has_load = false;
    let mut loop_defs = vec![false; func.types.len()];
    let mut loaded = vec![false; func.types.len()];
    for &b in blocks {
        if b != each.head
            && !cfg
                .preds_of(b)
                .iter()
                .all(|p| each.body.get(p.index()).copied().unwrap_or(false))
        {
            return false;
        }
        let data = &func.blocks[b.index()];
        if data.insts.is_empty() || has_bad_non_term(func, b.index()) {
            return false;
        }
        total_insts += data.insts.len();
        if total_insts > MAX_INSTS || !matches!(func.last(b), Some(Op::Jump(..) | Op::Brif(..))) {
            return false;
        }
        data.params
            .iter()
            .for_each(|&p| loop_defs[p.index()] = true);
        for &inst in &data.insts {
            let idata = &func.insts[inst.index()];
            if bad_op(&idata.op) {
                return false;
            }
            if let Some(res) = idata.result {
                loop_defs[res.index()] = true;
                match idata.op {
                    Op::Load(..) => {
                        has_load = true;
                        loaded[res.index()] = true;
                    }
                    Op::Binary(_, a, rhs) if loaded[a.index()] || loaded[rhs.index()] => {
                        loaded[res.index()] = true;
                    }
                    Op::Convert(_, a) if loaded[a.index()] => loaded[res.index()] = true,
                    _ => {}
                }
            }
        }
    }
    has_load
        && has_load_driven_exit(func, each, blocks, &loaded)
        && !has_escaping_defs(func, &each.body, &loop_defs)
}

fn emit_copy(
    func: &mut Function,
    blocks: &[Block],
    head: Block,
    next_head: Block,
    dst_blks: &[Block],
) {
    let mut vmap: Vec<(Value, Value)> = Vec::new();
    for (bi, &orig_b) in blocks.iter().enumerate() {
        let nb = dst_blks[bi];
        for p in func.blocks[orig_b.index()].params.clone() {
            let np = func.value_like(p);
            func.blocks[nb.index()].params.push(np);
            vmap.push((p, np));
        }
        for inst in func.blocks[orig_b.index()].insts.clone() {
            if let Some(res) = func.insts[inst.index()].result {
                let nr = func.value_like(res);
                vmap.push((res, nr));
            }
        }
    }
    for (bi, &orig_b) in blocks.iter().enumerate() {
        let nb = dst_blks[bi];
        for inst in func.blocks[orig_b.index()].insts.clone() {
            let mut op = func.insts[inst.index()].op.clone();
            op.map_operands(|v| remap_val(&vmap, v));
            match &mut op {
                Op::Jump(t, _) => *t = remap_target(*t, head, blocks, next_head, dst_blks),
                Op::Brif(_, t, _, f, _) => {
                    *t = remap_target(*t, head, blocks, next_head, dst_blks);
                    *f = remap_target(*f, head, blocks, next_head, dst_blks);
                }
                _ => {}
            }
            let res = func.insts[inst.index()].result.map(|r| remap_val(&vmap, r));
            let ni = func.add(op, res);
            func.blocks[nb.index()].insts.push(ni);
        }
    }
}

pub(super) fn unroll(func: &mut Function, cfg: &Cfg, each: &Loop) -> bool {
    let loops = cfg.loops();
    let Some(fresh) = loops.list.iter().find(|lp| lp.head == each.head) else {
        return false;
    };
    if !is_innermost(&loops, fresh)
        || !(2..=MAX_BLOCKS).contains(&fresh.size)
        || fresh.latches.is_empty()
        || fresh.latches.len() > 2
        || fresh.latches.contains(&fresh.head)
    {
        return false;
    }
    let blocks: Vec<Block> = fresh
        .body
        .iter()
        .enumerate()
        .filter(|&(_, &inside)| inside)
        .map(|(i, _)| Block(i as u32))
        .collect();
    if blocks.len() > MAX_BLOCKS || !scan_blocks(func, cfg, fresh, &blocks) {
        return false;
    }
    let head = fresh.head;
    let head_pos = blocks.iter().position(|&b| b == head).unwrap();
    let mut copy_blks: Vec<Vec<Block>> = Vec::with_capacity(FACTOR);
    copy_blks.push(blocks.clone());
    for _ in 1..FACTOR {
        let blks = (0..blocks.len())
            .map(|_| {
                let nb = Block(func.blocks.len() as u32);
                func.blocks.push(BlockData {
                    params: Vec::new(),
                    insts: Vec::new(),
                });
                nb
            })
            .collect();
        copy_blks.push(blks);
    }
    for k in 1..FACTOR {
        let next_head = copy_blks[(k + 1) % FACTOR][head_pos];
        emit_copy(func, &blocks, head, next_head, &copy_blks[k]);
    }
    let next_head = copy_blks[1][head_pos];
    for &latch in &fresh.latches {
        if let Some(&term) = func.blocks[latch.index()].insts.last() {
            match &mut func.insts[term.index()].op {
                Op::Jump(t, _) if *t == head => *t = next_head,
                Op::Brif(_, t, _, f, _) => {
                    if *t == head {
                        *t = next_head;
                    }
                    if *f == head {
                        *f = next_head;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::unroll;
    use crate::ir::{IntCC, Op, Type};
    use crate::verify::verify;
    use crate::{AbiParam, CallConv, Function, FunctionBuilder, Signature};

    fn build_scan_loop(escape_loaded: bool) -> Function {
        let mut sig = Signature::new(CallConv::Internal);
        sig.params.push(AbiParam::new(Type::I64));
        sig.params.push(AbiParam::new(Type::I64));
        sig.returns.push(AbiParam::new(Type::I64));
        let mut func = Function::new(sig);
        {
            let mut b = FunctionBuilder::new(&mut func);
            let entry = b.create_block();
            let head = b.create_block();
            let latch = b.create_block();
            let exit = b.create_block();
            b.append_block_params_for_function_params(entry);
            let entry_params = b.block_params(entry).to_vec();
            let (ptr, len) = (entry_params[0], entry_params[1]);
            let i_param = b.append_block_param(head, Type::I64);
            let out_param = b.append_block_param(exit, Type::I64);

            b.switch_to_block(entry);
            let zero = b.ins().iconst(Type::I64, 0);
            b.ins().jump(head, &[zero]);

            b.switch_to_block(head);
            let addr = b.ins().iadd(ptr, i_param);
            let byte = b.ins().load(Type::I8, addr, 0);
            let quote = b.ins().iconst(Type::I8, 34);
            let hit = b.ins().icmp(IntCC::Equal, byte, quote);
            b.ins().brif(hit, exit, &[i_param], latch, &[]);

            b.switch_to_block(latch);
            let one = b.ins().iconst(Type::I64, 1);
            let next_i = b.ins().iadd(i_param, one);
            let cont = b.ins().icmp(IntCC::UnsignedLessThan, next_i, len);
            b.ins().brif(cont, head, &[next_i], exit, &[next_i]);

            b.switch_to_block(exit);
            if escape_loaded {
                let ext = b.ins().uextend(Type::I64, byte);
                let sum = b.ins().iadd(out_param, ext);
                b.ins().return_(&[sum]);
            } else {
                b.ins().return_(&[out_param]);
            }
        }
        func
    }

    #[test]
    fn early_exit_unrolls_3x_and_verifies() {
        let mut func = build_scan_loop(false);
        let cfg = func.cfg();
        let lp = cfg.loops().list[0].clone();
        let before = func.blocks.len();
        assert!(unroll(&mut func, &cfg, &lp));
        func.bump_cfg();
        assert_eq!(func.blocks.len(), before + 4);
        verify(&func, crate::Target::host()).unwrap();
    }

    #[test]
    fn early_exit_rejects_escaping_loop_def() {
        let mut func = build_scan_loop(true);
        let cfg = func.cfg();
        let lp = cfg.loops().list[0].clone();
        assert!(!unroll(&mut func, &cfg, &lp));
    }

    #[test]
    fn early_exit_uses_fresh_loop_metadata_from_cfg() {
        let mut func = build_scan_loop(false);
        let stale_cfg = func.cfg();
        let stale_lp = stale_cfg.loops().list[0].clone();
        let head = stale_lp.head;
        let latch = stale_lp.latches[0];
        let mid = crate::ir::Block(func.blocks.len() as u32);
        let jump_to_latch = func.add(Op::Jump(latch, Vec::new()), None);
        func.blocks.push(crate::ir::BlockData {
            params: Vec::new(),
            insts: vec![jump_to_latch],
        });
        let term = *func.blocks[head.index()].insts.last().unwrap();
        if let Op::Brif(_, _, _, ref mut f, _) = func.insts[term.index()].op {
            *f = mid;
        }
        func.bump_cfg();
        let fresh_cfg = func.cfg();
        let before = func.blocks.len();
        assert!(unroll(&mut func, &fresh_cfg, &stale_lp));
        func.bump_cfg();
        assert_eq!(func.blocks.len(), before + 6);
        verify(&func, crate::Target::host()).unwrap();
    }

    #[test]
    fn early_exit_unrolls_on_x64_target() {
        let mut func = build_scan_loop(false);
        let before = func.blocks.len();
        let domain = crate::unroll::run(
            &mut func,
            crate::Target::find("x86_64-unknown-linux-gnu").unwrap(),
        );
        assert!(!domain.is_empty());
        assert!(func.blocks.len() > before);
        verify(
            &func,
            crate::Target::find("x86_64-unknown-linux-gnu").unwrap(),
        )
        .unwrap();
    }
}
