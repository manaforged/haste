use rustc_hash::FxHashMap as HashMap;

use super::{MemBase, MemLoc, MemRoot, Provenance};
use crate::ir::{AbiParam, AtomicOrd, Binary, Function, Inst, Op, StackSlot, Type, Value};
use crate::reloc::RuntimeSymbol;

pub(crate) fn may_alias(a: MemLoc, b: MemLoc, prov: &Provenance) -> bool {
    may_alias_at(a, b, prov, None)
}

fn span_base(prov: &Provenance, base: MemBase) -> MemBase {
    if let MemBase::Addr(v) = base
        && let Some((b, _, _)) = prov.spans.get(v.index()).copied().flatten()
    {
        return b;
    }
    base
}

fn roots_may_alias_at(
    (a_root, a_base): (MemRoot, MemBase),
    (b_root, b_base): (MemRoot, MemBase),
    prov: &Provenance,
    at: Option<Inst>,
) -> bool {
    match (a_root, b_root) {
        (MemRoot::CallerLoc, _) | (_, MemRoot::CallerLoc) => false,
        (MemRoot::ThreadCell(ta), MemRoot::ThreadCell(tb)) => ta == tb,
        (
            MemRoot::ThreadCell(_),
            MemRoot::Slot(_) | MemRoot::Global(_) | MemRoot::UniqueHeap(_),
        )
        | (
            MemRoot::Slot(_) | MemRoot::Global(_) | MemRoot::UniqueHeap(_),
            MemRoot::ThreadCell(_),
        ) => false,
        (MemRoot::Slot(sa), MemRoot::Slot(sb)) => sa == sb,
        (MemRoot::NoAliasParam(pa), MemRoot::NoAliasParam(pb)) => pa == pb,
        (MemRoot::Global(ga), MemRoot::Global(gb)) => ga == gb,
        (
            MemRoot::NoAliasParam(_),
            MemRoot::Slot(_) | MemRoot::Global(_) | MemRoot::ReadonlyParam(_),
        )
        | (
            MemRoot::Slot(_) | MemRoot::Global(_) | MemRoot::ReadonlyParam(_),
            MemRoot::NoAliasParam(_),
        )
        | (
            MemRoot::UniqueHeap(_),
            MemRoot::Slot(_)
            | MemRoot::NoAliasParam(_)
            | MemRoot::Global(_)
            | MemRoot::ReadonlyParam(_),
        )
        | (
            MemRoot::Slot(_)
            | MemRoot::NoAliasParam(_)
            | MemRoot::Global(_)
            | MemRoot::ReadonlyParam(_),
            MemRoot::UniqueHeap(_),
        ) => false,
        (MemRoot::UniqueHeap(Some(owner)), _) if b_base == MemBase::Addr(owner) => false,
        (_, MemRoot::UniqueHeap(Some(owner))) if a_base == MemBase::Addr(owner) => false,
        (MemRoot::NoAliasParam(p), MemRoot::Unknown)
        | (MemRoot::Unknown, MemRoot::NoAliasParam(p)) => !prov.noalias_unescaped(p),
        (MemRoot::Slot(_), _) if prov.is_incoming(b_base) => false,
        (_, MemRoot::Slot(_)) if prov.is_incoming(a_base) => false,
        (MemRoot::Slot(s), _) | (_, MemRoot::Slot(s)) => {
            !prov.slot_addr_unescaped(s) && !prov.slot_return_only(s) && prov.slot_escaped_at(s, at)
        }
        _ => true,
    }
}

fn base_may_alias_at(
    a: MemLoc,
    b_root: MemRoot,
    b_base: MemBase,
    prov: &Provenance,
    at: Option<Inst>,
) -> Option<bool> {
    if a.size == 0 {
        return Some(false);
    }
    if a.base == b_base || prov.has_private_frame() {
        return None;
    }
    if a.size != u32::MAX
        && !prov.spans.is_empty()
        && span_base(prov, a.base) == span_base(prov, b_base)
    {
        return None;
    }
    if matches!((a.root, b_root), (MemRoot::CallerLoc, MemRoot::CallerLoc)) {
        return None;
    }
    Some(roots_may_alias_at(
        (a.root, a.base),
        (b_root, b_base),
        prov,
        at,
    ))
}

pub(crate) fn may_alias_at(a: MemLoc, b: MemLoc, prov: &Provenance, at: Option<Inst>) -> bool {
    if a.size == 0 || b.size == 0 {
        return false;
    }
    if a.base == b.base {
        return a.overlaps(b);
    }
    if let Some(alias) = prov.frame_alias(a, b) {
        return alias;
    }
    if a.size != u32::MAX && b.size != u32::MAX {
        let (ba, alo, ahi) = prov.loc_span(a);
        let (bb, blo, bhi) = prov.loc_span(b);
        if ba == bb {
            return alo < bhi && blo < ahi;
        }
    }
    if matches!((a.root, b.root), (MemRoot::CallerLoc, MemRoot::CallerLoc)) {
        return a.overlaps(b);
    }
    roots_may_alias_at((a.root, a.base), (b.root, b.base), prov, at)
}

fn call_writes_noalias(params: &[AbiParam], args: &[Value], prov: &Provenance, p: u16) -> bool {
    args.iter().enumerate().any(|(i, arg)| {
        prov.param_roots.get(arg.index()).copied() == Some(MemRoot::NoAliasParam(p))
            && !params.get(i).is_some_and(|pa| pa.readonly)
    })
}

fn is_rodata_sym(func: &Function, sym: u32) -> bool {
    func.rodata_bytes.iter().any(|&(s, _)| s == sym)
}

/// Whether `loc` lies in a read-only global section (`func.rodata_bytes`).
pub(crate) fn is_rodata(func: &Function, loc: MemLoc) -> bool {
    matches!(loc.root, MemRoot::Global(sym) if is_rodata_sym(func, sym))
}

/// Whether `[off, off + bytes)` lies within `[0, size)` without underflow or overflow.
pub(crate) fn in_range(off: i64, bytes: u32, size: u32) -> bool {
    off >= 0
        && (off as u64)
            .checked_add(u64::from(bytes))
            .is_some_and(|end| end <= u64::from(size))
}

/// Whether `op` is a `StackStore` whose byte range in `slot` overlaps `[off, off + bytes)`.
pub(crate) fn stack_store_overlaps(
    func: &Function,
    op: &Op,
    slot: StackSlot,
    (off, bytes): (i32, u32),
) -> Option<bool> {
    let Op::StackStore(val, wslot, woff) = *op else {
        return None;
    };
    Some(
        wslot == slot
            && MemLoc::slot(slot, i64::from(off), bytes).overlaps(MemLoc::slot(
                wslot,
                i64::from(woff),
                func.ty(val).bytes(),
            )),
    )
}

/// Whether `op` is a volatile or atomic memory op or fence.
pub(crate) fn is_atomic_barrier(op: &Op) -> bool {
    matches!(
        op,
        Op::VolatileLoad(..)
            | Op::VolatileStore(..)
            | Op::AtomicLoad(..)
            | Op::AtomicStore(..)
            | Op::AtomicRmw(..)
            | Op::AtomicCas(..)
            | Op::Fence(..)
    )
}

/// Whether `op` prevents hoisting, sinking, or rematerializing memory accesses across it.
pub(crate) fn is_hard_barrier(op: &Op) -> bool {
    is_atomic_barrier(op)
        || matches!(
            op,
            Op::Call { .. }
                | Op::TryCall { .. }
                | Op::Trap
                | Op::Trapz(_)
                | Op::Assume(_)
                | Op::Binary(
                    Binary::Sdiv | Binary::Udiv | Binary::Srem | Binary::Urem,
                    ..
                )
        )
}

fn stack_store_clobbers(
    func: &Function,
    op: &Op,
    (val, slot, off): (Value, StackSlot, i32),
    loc: MemLoc,
    prov: &Provenance,
) -> bool {
    if let MemBase::Slot(lslot) = loc.base
        && loc.root == MemRoot::Slot(lslot)
        && let Ok(loff) = i32::try_from(loc.offset)
        && let Some(hit) = stack_store_overlaps(func, op, lslot, (loff, loc.size))
    {
        return hit;
    }
    may_alias(
        MemLoc::slot(slot, i64::from(off), func.ty(val).bytes()),
        loc,
        prov,
    )
}

pub(crate) fn clobbers(func: &Function, op: &Op, loc: MemLoc, prov: &Provenance) -> bool {
    clobbers_op(func, (op, None), loc, prov)
}

fn block_clobbers(addr: Value, loc: MemLoc, prov: &Provenance, at: Option<Inst>) -> bool {
    let w = prov.loc(addr, 0, u32::MAX);
    w.base == loc.base
        || (w.root != MemRoot::Unknown && w.root == loc.root)
        || may_alias_at(w, loc, prov, at)
}

fn slot_unescaped_at(loc: MemLoc, at: Option<Inst>, prov: &Provenance) -> bool {
    matches!(loc.root, MemRoot::Slot(s) if !prov.slot_is_escaped_at(s, at))
}

fn noalias_immune_to_atomic(op: &Op, loc: MemLoc, prov: &Provenance) -> bool {
    let MemRoot::NoAliasParam(p) = loc.root else {
        return false;
    };
    match *op {
        Op::AtomicLoad(..) | Op::Fence(_) => true,
        Op::AtomicStore(_, addr, _)
        | Op::AtomicRmw(_, _, addr, _)
        | Op::AtomicCas(_, addr, _, _) => {
            prov.noalias_unescaped(p) && prov.loc(addr, 0, 1).root != MemRoot::NoAliasParam(p)
        }
        _ => false,
    }
}

/// Whether `op`, run as instruction `at` when known, may overwrite `loc`; `at` rules out slots whose address leaves only later.
pub(crate) fn clobbers_op(
    func: &Function,
    (op, at): (&Op, Option<Inst>),
    loc: MemLoc,
    prov: &Provenance,
) -> bool {
    match *op {
        Op::StackStore(val, slot, off) => {
            stack_store_clobbers(func, op, (val, slot, off), loc, prov)
        }
        Op::Store(val, addr, off) => may_alias_at(
            prov.loc(addr, i64::from(off), func.ty(val).bytes()),
            loc,
            prov,
            at,
        ),
        Op::Move(dst, _, bytes) => may_alias_at(prov.loc(dst, 0, bytes), loc, prov, at),
        Op::Copy(dst, _, _) => block_clobbers(dst, loc, prov, at),
        Op::Call { callee, .. } if func.is_fresh_alloc(callee) => false,
        Op::Call {
            callee, ref args, ..
        } if let Some(rt) = prov.frame_runtime(callee) => {
            loc.root != MemRoot::CallerLoc
                && rt == RuntimeSymbol::Free
                && args
                    .first()
                    .is_none_or(|&freed| block_clobbers(freed, loc, prov, at))
        }
        Op::Call { sig, ref args, .. } | Op::TryCall { sig, ref args, .. } => match loc.root {
            MemRoot::Slot(s) => {
                if matches!(*op, Op::TryCall { .. }) {
                    !prov.slot_unescaped(s) && !prov.slot_call_readonly(s)
                } else {
                    !prov.slot_addr_unescaped(s)
                        && prov.slot_escaped_at(s, at)
                        && !prov.slot_call_readonly(s)
                        && (!prov.slot_return_only(s)
                            || args
                                .iter()
                                .any(|&arg| prov.loc(arg, 0, 1).root == MemRoot::Slot(s)))
                }
            }
            MemRoot::NoAliasParam(p) => {
                !prov.noalias_unescaped(p)
                    || call_writes_noalias(&func.sigs[sig.index()].params, args, prov, p)
            }
            _ => matches!(*op, Op::TryCall { .. }) || !prov.private_frame(loc),
        },
        _ => {
            is_atomic_barrier(op)
                && loc.root != MemRoot::CallerLoc
                && !(prov.private_frame(loc) && !prov.touches_frame(op))
                && !slot_unescaped_at(loc, at, prov)
                && !noalias_immune_to_atomic(op, loc, prov)
        }
    }
}

/// Whether `op` may overwrite `loc` for load forwarding; `Relaxed` and `Release` atomics cannot acquire writes from other threads.
pub(crate) fn clobbers_load(
    func: &Function,
    op: (&Op, Option<Inst>),
    loc: MemLoc,
    prov: &Provenance,
) -> bool {
    match *op.0 {
        Op::AtomicLoad(_, AtomicOrd::Relaxed) => false,
        Op::AtomicStore(val, addr, AtomicOrd::Relaxed | AtomicOrd::Release)
        | Op::AtomicRmw(_, AtomicOrd::Relaxed | AtomicOrd::Release, addr, val)
        | Op::AtomicCas(AtomicOrd::Relaxed | AtomicOrd::Release, addr, _, val) => {
            !slot_unescaped_at(loc, op.1, prov)
                && may_alias(prov.loc(addr, 0, func.ty(val).bytes()), loc, prov)
        }
        _ => clobbers_op(func, op, loc, prov),
    }
}

#[derive(Clone)]
enum LoadEntries {
    One([(i64, Type, Value); 1]),
    Many(Vec<(i64, Type, Value)>),
}

impl LoadEntries {
    #[inline]
    fn as_slice(&self) -> &[(i64, Type, Value)] {
        match self {
            Self::One(one) => one,
            Self::Many(many) => many,
        }
    }

    #[inline]
    fn store(&mut self, offset: i64, ty: Type, value: Value) {
        match self {
            Self::One([entry]) => {
                if entry.0 == offset && entry.1 == ty {
                    entry.2 = value;
                } else {
                    let prev = *entry;
                    *self = Self::Many(vec![prev, (offset, ty, value)]);
                }
            }
            Self::Many(list) => {
                if let Some(entry) = list
                    .iter_mut()
                    .find(|(off, t, _)| *off == offset && *t == ty)
                {
                    entry.2 = value;
                } else {
                    list.push((offset, ty, value));
                }
            }
        }
    }

    #[inline]
    fn retain_non_empty(&mut self, mut keep: impl FnMut(i64, Type, Value) -> bool) -> bool {
        match self {
            Self::One([(off, t, v)]) => keep(*off, *t, *v),
            Self::Many(list) => {
                list.retain(|&(off, t, v)| keep(off, t, v));
                !list.is_empty()
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct KnownLoads {
    slots: HashMap<StackSlot, LoadEntries>,
    addrs: HashMap<MemBase, (MemRoot, LoadEntries)>,
}

fn write_may_alias_any_slot(wloc: MemLoc, prov: &Provenance) -> bool {
    if prov.has_private_frame() {
        return true;
    }
    if matches!(
        wloc.root,
        MemRoot::CallerLoc
            | MemRoot::ThreadCell(_)
            | MemRoot::NoAliasParam(_)
            | MemRoot::UniqueHeap(_)
    ) {
        return false;
    }
    if prov.is_incoming(wloc.base) {
        return false;
    }
    if matches!(wloc.root, MemRoot::Slot(_)) {
        return true;
    }
    prov.any_slot_escaped()
}

impl KnownLoads {
    pub(crate) fn new() -> Self {
        Self {
            slots: HashMap::default(),
            addrs: HashMap::default(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty() && self.addrs.is_empty()
    }

    pub(crate) fn get(&self, base: MemBase, offset: i64, ty: Type) -> Option<Value> {
        self.entries_for(base)
            .iter()
            .find(|&&(off, t, _)| off == offset && t == ty)
            .map(|&(_, _, val)| val)
    }

    pub(crate) fn entries_for(&self, base: MemBase) -> &[(i64, Type, Value)] {
        match base {
            MemBase::Slot(s) => self.slots.get(&s).map_or(&[], LoadEntries::as_slice),
            _ => self
                .addrs
                .get(&base)
                .map_or(&[], |entry| entry.1.as_slice()),
        }
    }

    pub(crate) fn remember(&mut self, loc: MemLoc, ty: Type, value: Value) {
        match loc.base {
            MemBase::Slot(s) => {
                self.slots
                    .entry(s)
                    .and_modify(|list| list.store(loc.offset, ty, value))
                    .or_insert_with(|| LoadEntries::One([(loc.offset, ty, value)]));
            }
            _ => {
                self.addrs
                    .entry(loc.base)
                    .and_modify(|(_, list)| list.store(loc.offset, ty, value))
                    .or_insert_with(|| (loc.root, LoadEntries::One([(loc.offset, ty, value)])));
            }
        }
    }

    pub(crate) fn write(&mut self, loc: MemLoc, ty: Type, value: Value, prov: &Provenance) {
        self.write_at(loc, ty, value, prov, None);
    }

    fn retain_slot(&mut self, s: StackSlot, wloc: MemLoc, prov: &Provenance, at: Option<Inst>) {
        if let Some(entries) = self.slots.get_mut(&s) {
            let keep = if wloc.base == MemBase::Slot(s) && !prov.has_private_frame() {
                entries
                    .retain_non_empty(|off, t, _| !wloc.overlaps(MemLoc::slot(s, off, t.bytes())))
            } else {
                entries.retain_non_empty(|off, t, _| {
                    !may_alias_at(wloc, MemLoc::slot(s, off, t.bytes()), prov, at)
                })
            };
            if !keep {
                self.slots.remove(&s);
            }
        }
    }

    fn retain_slots_for_write(&mut self, wloc: MemLoc, prov: &Provenance, at: Option<Inst>) {
        if self.slots.is_empty() || !write_may_alias_any_slot(wloc, prov) {
            return;
        }
        if !prov.has_private_frame()
            && let MemRoot::Slot(s) = wloc.root
        {
            self.retain_slot(s, wloc, prov, at);
            return;
        }
        self.slots.retain(|&s, entries| {
            let base = MemBase::Slot(s);
            let root = MemRoot::Slot(s);
            match base_may_alias_at(wloc, root, base, prov, at) {
                Some(false) => true,
                Some(true) => false,
                None => entries.retain_non_empty(|off, t, _| {
                    !may_alias_at(wloc, MemLoc::slot(s, off, t.bytes()), prov, at)
                }),
            }
        });
    }

    fn retain_non_aliasing(
        &mut self,
        wloc: MemLoc,
        prov: &Provenance,
        at: Option<Inst>,
        preserve_imm: Option<&Function>,
    ) {
        if wloc.size == 0 || self.is_empty() {
            return;
        }
        if let MemBase::Slot(s) = wloc.base
            && wloc.root == MemRoot::Slot(s)
            && prov.slot_direct_only(s)
        {
            self.retain_slot(s, wloc, prov, at);
            return;
        }
        self.retain_slots_for_write(wloc, prov, at);
        if self.addrs.is_empty() {
            return;
        }
        self.addrs.retain(|&base, (root, entries)| {
            if let Some(func) = preserve_imm {
                match *root {
                    MemRoot::Global(sym) if is_rodata_sym(func, sym) => return true,
                    MemRoot::ReadonlyParam(_) if wloc.root != *root => return true,
                    _ => {}
                }
            }
            match base_may_alias_at(wloc, *root, base, prov, at) {
                Some(false) => true,
                Some(true) => false,
                None => entries.retain_non_empty(|off, t, _| {
                    !may_alias_at(wloc, MemLoc::new(*root, base, off, t.bytes()), prov, at)
                }),
            }
        });
    }

    pub(crate) fn write_at(
        &mut self,
        loc: MemLoc,
        ty: Type,
        value: Value,
        prov: &Provenance,
        at: Option<Inst>,
    ) {
        self.retain_non_aliasing(loc, prov, at, None);
        self.remember(loc, ty, value);
    }

    pub(crate) fn write_at_preserving(
        &mut self,
        func: &Function,
        loc: MemLoc,
        ty: Type,
        value: Value,
        prov: &Provenance,
        at: Option<Inst>,
    ) {
        self.retain_non_aliasing(loc, prov, at, Some(func));
        self.remember(loc, ty, value);
    }

    pub(crate) fn invalidate_preserving(
        &mut self,
        func: &Function,
        op: (&Op, Option<Inst>),
        prov: &Provenance,
    ) {
        self.invalidate_inner(func, op, prov, true);
    }

    fn invalidate_copy(
        &mut self,
        func: &Function,
        dst: Value,
        at: Option<Inst>,
        prov: &Provenance,
        preserve_imm: bool,
    ) {
        let w = prov.loc(dst, 0, u32::MAX);
        if !self.slots.is_empty() && write_may_alias_any_slot(w, prov) {
            if !prov.has_private_frame()
                && let MemRoot::Slot(s) = w.root
            {
                self.slots.remove(&s);
            } else {
                self.slots.retain(|&s, entries| {
                    let base = MemBase::Slot(s);
                    let root = MemRoot::Slot(s);
                    if w.base == base || w.root == root {
                        return false;
                    }
                    match base_may_alias_at(w, root, base, prov, at) {
                        Some(false) => true,
                        Some(true) => false,
                        None => entries.retain_non_empty(|off, t, _| {
                            !may_alias_at(w, MemLoc::slot(s, off, t.bytes()), prov, at)
                        }),
                    }
                });
            }
        }
        self.addrs.retain(|&base, (root, entries)| {
            if preserve_imm {
                match *root {
                    MemRoot::Global(sym) if is_rodata_sym(func, sym) => return true,
                    MemRoot::ReadonlyParam(_) => return w.root != *root,
                    _ => {}
                }
            }
            if w.base == base || (w.root != MemRoot::Unknown && w.root == *root) {
                return false;
            }
            match base_may_alias_at(w, *root, base, prov, at) {
                Some(false) => true,
                Some(true) => false,
                None => entries.retain_non_empty(|off, t, _| {
                    !may_alias_at(w, MemLoc::new(*root, base, off, t.bytes()), prov, at)
                }),
            }
        });
    }

    fn invalidate_inner(
        &mut self,
        func: &Function,
        op: (&Op, Option<Inst>),
        prov: &Provenance,
        preserve_imm: bool,
    ) {
        if self.is_empty() {
            return;
        }
        let imm = preserve_imm.then_some(func);
        match *op.0 {
            Op::AtomicLoad(_, AtomicOrd::Relaxed) => return,
            Op::Call { callee, .. } if func.is_fresh_alloc(callee) => return,
            Op::Store(val, addr, off) => {
                let w = prov.loc(addr, i64::from(off), func.ty(val).bytes());
                self.retain_non_aliasing(w, prov, op.1, imm);
                return;
            }
            Op::StackStore(val, slot, off) => {
                let w = MemLoc::slot(slot, i64::from(off), func.ty(val).bytes());
                self.retain_non_aliasing(w, prov, None, imm);
                return;
            }
            Op::Move(dst, _, bytes) => {
                let w = prov.loc(dst, 0, bytes);
                self.retain_non_aliasing(w, prov, op.1, imm);
                return;
            }
            Op::Copy(dst, _, _) => {
                self.invalidate_copy(func, dst, op.1, prov, preserve_imm);
                return;
            }
            _ => {}
        }
        let atomic_write = match *op.0 {
            Op::AtomicStore(val, addr, _)
            | Op::AtomicRmw(_, _, addr, val)
            | Op::AtomicCas(_, addr, _, val) => Some(prov.loc(addr, 0, func.ty(val).bytes())),
            _ => None,
        };
        let base_uniform = !prov.has_private_frame()
            && matches!(
                *op.0,
                Op::Call { .. }
                    | Op::TryCall { .. }
                    | Op::Fence(..)
                    | Op::VolatileLoad(..)
                    | Op::VolatileStore(..)
                    | Op::AtomicLoad(..)
            );
        if !self.slots.is_empty() && (prov.has_private_frame() || prov.any_slot_escaped()) {
            self.slots.retain(|&s, entries| {
                if base_uniform {
                    return !clobbers_load(func, op, MemLoc::slot(s, 0, 1), prov);
                }
                entries.retain_non_empty(|off, t, _| {
                    !clobbers_load(func, op, MemLoc::slot(s, off, t.bytes()), prov)
                })
            });
        }
        self.addrs.retain(|&base, (root, entries)| {
            if preserve_imm {
                match *root {
                    MemRoot::Global(sym) if is_rodata_sym(func, sym) => return true,
                    MemRoot::ReadonlyParam(_) => {
                        return retain_readonly_atomic(atomic_write, (*root, base), entries, prov);
                    }
                    _ => {}
                }
            }
            if base_uniform {
                return !clobbers_load(func, op, MemLoc::new(*root, base, 0, 1), prov);
            }
            entries.retain_non_empty(|off, t, _| {
                !clobbers_load(func, op, MemLoc::new(*root, base, off, t.bytes()), prov)
            })
        });
    }
}

fn retain_readonly_atomic(
    atomic_write: Option<MemLoc>,
    (root, base): (MemRoot, MemBase),
    entries: &mut LoadEntries,
    prov: &Provenance,
) -> bool {
    let Some(w) = atomic_write else {
        return true;
    };
    if w.root != root {
        return true;
    }
    match base_may_alias_at(w, root, base, prov, None) {
        Some(false) => true,
        Some(true) => false,
        None => entries.retain_non_empty(|off, t, _| {
            !may_alias(w, MemLoc::new(root, base, off, t.bytes()), prov)
        }),
    }
}
