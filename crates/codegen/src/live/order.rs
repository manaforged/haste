use crate::cfg::{Cfg, Loops};
use crate::ir::{Block, Function, IntCC, Op};

pub(crate) fn cold(func: &Function) -> Vec<bool> {
    let cfg = func.cfg();
    cold_with(func, &cfg)
}

fn cold_with(func: &Function, cfg: &Cfg) -> Vec<bool> {
    let mut cold = vec![true; func.blocks.len()];
    let mut work = Vec::new();
    for b in 0..func.blocks.len() {
        let block = Block(b as u32);
        if matches!(func.last(block), Some(Op::Return(_))) {
            cold[b] = false;
            work.push(block);
        }
    }
    while let Some(block) = work.pop() {
        for &pred in cfg.preds_of(block) {
            if std::mem::replace(&mut cold[pred.index()], false) {
                work.push(pred);
            }
        }
    }
    if let Some(entry) = func.entry {
        cold[entry.index()] = false;
    }
    cold
}

pub(crate) fn has_regular_call(func: &Function, block: Block) -> bool {
    func.blocks[block.index()]
        .insts
        .iter()
        .any(|&inst| match &func.insts[inst.index()].op {
            Op::Call { callee, .. } | Op::TryCall { callee, .. } => !func.is_thread_cell(*callee),
            _ => false,
        })
}

fn has_caller_loc_call(func: &Function, zeros: &[bool], block: Block) -> bool {
    !zeros.is_empty()
        && func.blocks[block.index()].insts.iter().any(|&inst| {
            func.caller_loc_result(&func.insts[inst.index()].op, |v| zeros[v.index()])
                .is_some()
        })
}

fn has_atomic_rmw(func: &Function, block: Block) -> bool {
    func.blocks[block.index()].insts.iter().any(|&inst| {
        matches!(
            func.insts[inst.index()].op,
            Op::AtomicCas(..) | Op::AtomicRmw(..)
        )
    })
}

fn arm_has_atomic_call_detour(func: &Function, cfg: &Cfg, arm: Block, stop: Block) -> bool {
    if !has_atomic_rmw(func, arm) {
        return false;
    }
    let mut visited = [arm; 16];
    let mut len = 1;
    let mut stack = vec![arm];
    while let Some(cur) = stack.pop() {
        for s in func.successors(cur) {
            if s == stop || !cfg.dominates(arm, s) {
                continue;
            }
            if has_regular_call(func, s) {
                return true;
            }
            if len < visited.len() && !visited[..len].contains(&s) {
                visited[len] = s;
                len += 1;
                stack.push(s);
            }
        }
    }
    false
}

fn arm_inevitably_calls(
    func: &Function,
    cfg: &Cfg,
    cold: &[bool],
    (root, cur, stop, depth): (Block, Block, Option<Block>, u8),
) -> bool {
    if has_regular_call(func, cur) {
        return true;
    }
    if depth >= 3 {
        return false;
    }
    match func.last(cur) {
        Some(&Op::Jump(t, _)) if Some(t) != stop && t != cur && cfg.dominates(root, t) => {
            cold[t.index()] || arm_inevitably_calls(func, cfg, cold, (root, t, stop, depth + 1))
        }
        Some(&Op::Brif(_, t, _, e, _)) if t != e => [t, e].into_iter().all(|s| {
            Some(s) != stop
                && s != cur
                && cfg.dominates(root, s)
                && (cold[s.index()]
                    || arm_inevitably_calls(func, cfg, cold, (root, s, stop, depth + 1)))
        }),
        _ => false,
    }
}

struct DetourCtx<'a> {
    cfg: &'a Cfg,
    loops: &'a Loops,
    cold: &'a [bool],
    is_latch: &'a [bool],
    is_head: &'a [bool],
    zeros: &'a [bool],
}

fn is_call_detour_arm(
    func: &Function,
    ctx: &DetourCtx<'_>,
    parent: Block,
    arm: Block,
    other: Block,
) -> bool {
    let direct_rejoin = ctx
        .cfg
        .preds_of(other)
        .iter()
        .any(|&q| ctx.cfg.dominates(arm, q));
    let jump_rejoin = !direct_rejoin
        && matches!(
            func.last(other),
            Some(&Op::Jump(m, _)) if m != other && ctx.cfg.preds_of(m).iter().any(|&q| ctx.cfg.dominates(arm, q))
        );
    let fast_ret = !direct_rejoin
        && !jump_rejoin
        && matches!(func.last(other), Some(Op::Return(_)))
        && !has_regular_call(func, other)
        && !has_caller_loc_call(func, ctx.zeros, other);
    let rejoins = direct_rejoin || jump_rejoin || fast_ret;
    let stop = if direct_rejoin {
        Some(other)
    } else if let Some(&Op::Jump(m, _)) = func.last(other).filter(|_| jump_rejoin) {
        Some(m)
    } else {
        None
    };
    let arm_calls = arm_inevitably_calls(func, ctx.cfg, ctx.cold, (arm, arm, stop, 0))
        || (direct_rejoin && arm_has_atomic_call_detour(func, ctx.cfg, arm, other));
    let colder = (arm_calls && (direct_rejoin || !has_regular_call(func, other)))
        || (has_caller_loc_call(func, ctx.zeros, arm)
            && (direct_rejoin || !has_caller_loc_call(func, ctx.zeros, other)));
    !(Some(arm) == func.entry
        || ctx.cold[arm.index()]
        || ctx.cold[other.index()]
        || ctx.is_head[arm.index()]
        || ctx.is_latch[arm.index()]
        || ctx.cfg.single_pred(arm) != Some(parent)
        || ctx.loops.depth_of(other) < ctx.loops.depth_of(arm)
        || !colder
        || !rejoins
        || ctx.loops.list.iter().any(|l| {
            l.body[parent.index()] && l.latches.iter().any(|&lt| ctx.cfg.dominates(arm, lt))
        }))
}

fn call_detours(
    func: &Function,
    cfg: &Cfg,
    loops: &Loops,
    cold: &[bool],
    is_latch: &[bool],
) -> Vec<bool> {
    let n = func.blocks.len();
    let zeros = func.thread_cell_zeros();
    let mut deferred = vec![false; n];
    let mut is_head = vec![false; n];
    loops
        .list
        .iter()
        .for_each(|each| is_head[each.head.index()] = true);
    let ctx = DetourCtx {
        cfg,
        loops,
        cold,
        is_latch,
        is_head: &is_head,
        zeros: &zeros,
    };
    let mut is_root = vec![false; n];
    let mut any = false;
    for b in 0..n {
        let p = Block(b as u32);
        let Some(&Op::Brif(_, then, _, otherwise, _)) = func.last(p) else {
            continue;
        };
        if then == otherwise {
            continue;
        }
        for (arm, other) in [(then, otherwise), (otherwise, then)] {
            if is_call_detour_arm(func, &ctx, p, arm, other) {
                is_root[arm.index()] = true;
                any = true;
            }
        }
    }
    if any {
        for b in 0..n {
            let mut cur = Some(Block(b as u32));
            while let Some(c) = cur {
                if is_root[c.index()] {
                    deferred[b] = true;
                    break;
                }
                cur = cfg.idom[c.index()].filter(|&d| d != c);
            }
        }
    }
    deferred
}

/// Returns `(cold, deferred)` blocks for `func` using precomputed `cfg` and `loops`.
pub(crate) fn cold_and_detours(
    func: &Function,
    cfg: &Cfg,
    loops: &Loops,
) -> (Vec<bool>, Vec<bool>) {
    let cold = cold_with(func, cfg);
    let mut is_latch = vec![false; func.blocks.len()];
    loops
        .list
        .iter()
        .flat_map(|each| &each.latches)
        .for_each(|latch| is_latch[latch.index()] = true);
    let deferred = call_detours(func, cfg, loops, &cold, &is_latch);
    (cold, deferred)
}

/// Fast reverse-postorder block layout for `Effort::Quick`, skipping CFG dominators, loops, and cold-block partitioning.
pub(crate) fn quick_order(func: &Function) -> Vec<Block> {
    let Some(entry) = func.entry else {
        return Vec::new();
    };
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack = vec![(entry, false)];
    while let Some((block, done)) = stack.pop() {
        if done {
            post.push(block);
            continue;
        }
        if std::mem::replace(&mut visited[block.index()], true) {
            continue;
        }
        stack.push((block, true));
        for succ in func.successors(block) {
            if !visited[succ.index()] {
                stack.push((succ, false));
            }
        }
    }
    post.reverse();
    post.retain(|block| *block == entry || !func.blocks[block.index()].insts.is_empty());
    post.extend(
        (0..n as u32)
            .map(Block)
            .filter(|b| !visited[b.index()] && !func.blocks[b.index()].insts.is_empty()),
    );
    post
}

fn loop_side_arms(
    func: &Function,
    cfg: &Cfg,
    loops: &Loops,
    cold: &[bool],
    deferred: &[bool],
) -> Vec<Option<usize>> {
    let n = func.blocks.len();
    let mut owner: Vec<Option<usize>> = vec![None; n];
    let mut is_head = vec![false; n];
    for (li, lp) in loops.list.iter().enumerate() {
        is_head[lp.head.index()] = true;
        for b in 0..n {
            if lp.body[b] && owner[b].is_none_or(|prev| lp.depth > loops.list[prev].depth) {
                owner[b] = Some(li);
            }
        }
    }
    let mut defs = vec![None; func.types.len()];
    for inst in 0..func.insts.len() {
        if let Some(res) = func.insts[inst].result {
            defs[res.index()] = Some(inst);
        }
    }
    let is_nonzero_const = |v: crate::ir::Value| -> bool {
        defs[v.index()].is_some_and(|i| matches!(func.insts[i].op, Op::Const(c) if c != 0))
    };
    let mut side = vec![None; n];
    for b in 0..n {
        let Some(li) = owner[b] else { continue };
        let blk = Block(b as u32);
        let Some(&Op::Brif(cond, t, _, e, _)) = func.last(blk) else {
            continue;
        };
        if t == e {
            continue;
        }
        let Some(ci) = defs[cond.index()] else {
            continue;
        };
        let (u, l) = match func.insts[ci].op {
            Op::Icmp(IntCC::Equal, a, rhs) if is_nonzero_const(a) || is_nonzero_const(rhs) => {
                (t, e)
            }
            Op::Icmp(IntCC::NotEqual, a, rhs) if is_nonzero_const(a) || is_nonzero_const(rhs) => {
                (e, t)
            }
            _ => continue,
        };
        if cold[u.index()]
            || deferred[u.index()]
            || is_head[u.index()]
            || owner[u.index()] != Some(li)
        {
            continue;
        }
        if cfg.preds_of(u).len() != 1 || owner[l.index()] != Some(li) {
            continue;
        }
        let shares_loop_succ = func.successors(u).any(|su| {
            su != u
                && su != l
                && loops.list[li].body[su.index()]
                && func.successors(l).any(|sl| sl == su)
        });
        if shares_loop_succ {
            side[u.index()] = Some(li);
        }
    }
    side
}

fn sink_loop_side_arms(hot: Vec<Block>, loops: &Loops, side: &[Option<usize>]) -> Vec<Block> {
    if side.iter().all(Option::is_none) {
        return hot;
    }
    let mut deferred_per_loop: Vec<Vec<Block>> = vec![Vec::new(); loops.list.len()];
    let mut main = Vec::with_capacity(hot.len());
    for blk in hot {
        if let Some(li) = side[blk.index()] {
            deferred_per_loop[li].push(blk);
        } else {
            main.push(blk);
        }
    }
    let mut last_pos: Vec<Option<usize>> = vec![None; loops.list.len()];
    for (pos, &blk) in main.iter().enumerate() {
        for (li, lp) in loops.list.iter().enumerate() {
            if !deferred_per_loop[li].is_empty() && lp.body[blk.index()] {
                last_pos[li] = Some(pos);
            }
        }
    }
    let mut after: Vec<Vec<Block>> = vec![Vec::new(); main.len()];
    let mut trailing = Vec::new();
    for (li, blks) in deferred_per_loop.into_iter().enumerate() {
        if blks.is_empty() {
            continue;
        }
        if let Some(pos) = last_pos[li] {
            after[pos].extend(blks);
        } else {
            trailing.extend(blks);
        }
    }
    let mut out = Vec::with_capacity(main.len() + trailing.len());
    for (pos, blk) in main.into_iter().enumerate() {
        out.push(blk);
        out.extend(after[pos].iter().copied());
    }
    out.extend(trailing);
    out
}

pub(crate) fn order(func: &Function) -> Vec<Block> {
    let Some(entry) = func.entry else {
        return Vec::new();
    };
    let cfg = func.cfg();
    let loops = cfg.loops();
    let cold = cold_with(func, &cfg);
    let mut is_latch = vec![false; func.blocks.len()];
    loops
        .list
        .iter()
        .flat_map(|each| &each.latches)
        .for_each(|latch| is_latch[latch.index()] = true);
    let deferred = call_detours(func, &cfg, loops, &cold, &is_latch);
    let is_cold = |block: Block| cold[block.index()] || deferred[block.index()];
    let mut visited = vec![false; func.blocks.len()];
    let mut post = Vec::with_capacity(func.blocks.len());
    let mut stack = vec![(entry, false)];
    while let Some((block, done)) = stack.pop() {
        if done {
            post.push(block);
            continue;
        }
        if std::mem::replace(&mut visited[block.index()], true) {
            continue;
        }
        stack.push((block, true));
        let mut succs: Vec<Block> = func
            .successors(block)
            .filter(|succ| !visited[succ.index()])
            .collect();
        succs.sort_by_key(|&succ| {
            std::cmp::Reverse((!is_cold(succ), loops.depth_of(succ), is_latch[succ.index()]))
        });
        for succ in succs {
            stack.push((succ, false));
        }
    }
    post.reverse();
    let mut order = post;
    let mut placed = vec![false; func.blocks.len()];
    order.iter().for_each(|block| placed[block.index()] = true);
    order.retain(|block| *block == entry || !func.blocks[block.index()].insts.is_empty());
    order.extend(
        (0..func.blocks.len() as u32)
            .map(Block)
            .filter(|block| !placed[block.index()] && !func.blocks[block.index()].insts.is_empty()),
    );
    let side = loop_side_arms(func, &cfg, loops, &cold, &deferred);
    let mut hot = Vec::with_capacity(order.len());
    let mut cold = Vec::new();
    for block in order {
        if is_cold(block) {
            cold.push(block);
        } else {
            hot.push(block);
        }
    }
    let mut hot = sink_loop_side_arms(hot, loops, &side);
    hot.extend(cold);
    hot
}

const TEST_LIMIT: usize = 4;

pub(crate) fn copied_tests(func: &Function, order: &[Block]) -> Vec<bool> {
    let rank = Cfg::ranks(order, func.blocks.len());
    let mut copied = vec![false; func.insts.len()];
    for (at, &latch) in order.iter().enumerate() {
        let Some(&last) = func.blocks[latch.index()].insts.last() else {
            continue;
        };
        let Op::Jump(head, _) = func.insts[last.index()].op else {
            continue;
        };
        let insts = &func.blocks[head.index()].insts;
        let calls = insts
            .iter()
            .any(|inst| matches!(func.insts[inst.index()].op, Op::Call { .. }));
        copied[last.index()] = rank[head.index()] < at
            && insts.len() <= TEST_LIMIT
            && !calls
            && matches!(func.last(head), Some(Op::Brif(..)));
    }
    copied
}

#[cfg(test)]
mod tests {
    use super::order;
    use crate::ir::{IntCC, Type};
    use crate::{AbiParam, CallConv, Function, FunctionBuilder, Signature};

    fn build_loop_diamond(match_const: i64) -> (Function, Vec<crate::ir::Block>) {
        let mut sig = Signature::new(CallConv::Internal);
        sig.params.push(AbiParam::new(Type::I64));
        sig.params.push(AbiParam::new(Type::I64));
        sig.returns.push(AbiParam::new(Type::I64));
        let mut func = Function::new(sig);
        let blks = {
            let mut b = FunctionBuilder::new(&mut func);
            let entry = b.create_block();
            let head0 = b.create_block();
            let rare0 = b.create_block();
            let common0 = b.create_block();
            let head1 = b.create_block();
            let exit = b.create_block();
            b.append_block_params_for_function_params(entry);
            let params = b.block_params(entry).to_vec();
            let (ptr, len) = (params[0], params[1]);
            let i0 = b.append_block_param(head0, Type::I64);
            let i1 = b.append_block_param(head1, Type::I64);
            let out = b.append_block_param(exit, Type::I64);

            b.switch_to_block(entry);
            let zero = b.ins().iconst(Type::I64, 0);
            b.ins().jump(head0, &[zero]);

            b.switch_to_block(head0);
            let addr = b.ins().iadd(ptr, i0);
            let byte = b.ins().load(Type::I8, addr, 0);
            let needle = b.ins().iconst(Type::I8, match_const);
            let is_rare = b.ins().icmp(IntCC::Equal, byte, needle);
            b.ins().brif(is_rare, rare0, &[], common0, &[]);

            b.switch_to_block(rare0);
            let two = b.ins().iconst(Type::I64, 2);
            let n2 = b.ins().iadd(i0, two);
            let c2 = b.ins().icmp(IntCC::UnsignedLessThan, n2, len);
            b.ins().brif(c2, head1, &[n2], exit, &[n2]);

            b.switch_to_block(common0);
            let one = b.ins().iconst(Type::I64, 1);
            let n1 = b.ins().iadd(i0, one);
            let c1 = b.ins().icmp(IntCC::UnsignedLessThan, n1, len);
            b.ins().brif(c1, head1, &[n1], exit, &[n1]);

            b.switch_to_block(head1);
            let one2 = b.ins().iconst(Type::I64, 1);
            let n3 = b.ins().iadd(i1, one2);
            let c3 = b.ins().icmp(IntCC::UnsignedLessThan, n3, len);
            b.ins().brif(c3, head0, &[n3], exit, &[n3]);

            b.switch_to_block(exit);
            b.ins().return_(&[out]);
            vec![entry, head0, rare0, common0, head1, exit]
        };
        (func, blks)
    }

    #[test]
    fn order_sinks_nonzero_const_equality_side_arm_after_loop() {
        let (func, blks) = build_loop_diamond(92);
        let ord = order(&func);
        let pos = |b| ord.iter().position(|&x| x == b).unwrap();
        let (head0, rare0, common0, head1) = (blks[1], blks[2], blks[3], blks[4]);
        assert!(pos(head0) < pos(common0));
        assert_eq!(pos(common0) + 1, pos(head1));
        assert!(pos(head1) < pos(rare0));
    }

    #[test]
    fn order_keeps_zero_const_equality_arm_in_place() {
        let (func, blks) = build_loop_diamond(0);
        let ord = order(&func);
        let pos = |b| ord.iter().position(|&x| x == b).unwrap();
        let (rare0, head1) = (blks[2], blks[4]);
        assert!(pos(rare0) < pos(head1));
    }
}
