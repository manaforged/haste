use std::cell::RefCell;

use crate::ir::{Binary, Convert, Function, Op, Type, Value};

use super::rel::{Path, Reached, Rel, RelKind, RevReach, UNSIGNED, kind_bit, val_bit};
use super::transfer::{transfer, unwrapped, valid};
use super::{Fact, Ranges};

const CHAIN_STEPS: usize = 4;
const OPERAND_MEMO: usize = 4;

type Chain = ([(Value, Value, u64, u64); CHAIN_STEPS], usize);
type Steps = ([(Value, u64); CHAIN_STEPS], usize);

/// The values a path's unsigned and equal relations on one type bound from below, each with its non-wrapping add-const chain once asked for; cleared whenever the path changes.
#[derive(Default)]
pub(super) struct Uppers(RefCell<Bounded>);

#[derive(Default)]
struct Bounded {
    ty: Option<Type>,
    add_mask: u128,
    values: Vec<(Value, bool, Option<Steps>)>,
}

impl Clone for Uppers {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl Uppers {
    /// Forgets what was kept, after the path's facts, relations or no-wrap adds change.
    pub(super) fn clear(&mut self) {
        self.0.get_mut().ty = None;
    }
}

fn is_iadd(func: &Function, ranges: &Ranges, v: Value) -> bool {
    matches!(ranges.op(func, v), Some(Op::Binary(Binary::Iadd, ..)))
}

#[derive(Clone, Copy)]
struct AddQuery {
    ty: Type,
    b: Value,
    into_b: bool,
    strict: bool,
}

impl Bounded {
    fn of(
        &mut self,
        func: &Function,
        ranges: &Ranges,
        rels: &[Rel],
        mut mask: u64,
        ty: Type,
    ) -> (&mut [(Value, bool, Option<Steps>)], u128) {
        if self.ty != Some(ty) {
            self.values.clear();
            self.add_mask = 0;
            let mut seen_mask = 0_u128;
            while mask != 0 {
                let r = rels[mask.trailing_zeros() as usize];
                mask &= mask - 1;
                if r.ty != ty {
                    continue;
                }
                let ends = match r.kind {
                    RelKind::Ult | RelKind::Ule => [Some(r.lhs), None],
                    RelKind::Eq => [Some(r.lhs), Some(r.rhs)],
                    _ => [None, None],
                };
                for s in ends.into_iter().flatten() {
                    let bit = val_bit(s);
                    if seen_mask & bit != 0 && self.values.iter().any(|&(seen, _, _)| seen == s) {
                        continue;
                    }
                    seen_mask |= bit;
                    let is_add = is_iadd(func, ranges, s);
                    let idx = self.values.len();
                    if is_add {
                        self.add_mask |= 1_u128 << idx;
                    }
                    self.values.push((s, is_add, None));
                }
            }
            self.ty = Some(ty);
        }
        (&mut self.values, self.add_mask)
    }
}

impl Path {
    pub(super) fn is_no_wrap_pair(
        &self,
        ranges: &Ranges,
        ty: Type,
        base: Value,
        c: Value,
        k: u64,
    ) -> bool {
        self.has_no_wrap_add(base, c)
            || self
                .bounds(ranges, base)
                .1
                .checked_add(k)
                .is_some_and(|hi| hi <= ty.unsigned_max())
    }

    pub(super) fn reaches_upper_at_most(
        &self,
        ranges: &Ranges,
        ty: Type,
        start: Value,
        limit: u64,
    ) -> bool {
        self.min_reachable_hi(ranges, ty, start) <= limit
    }

    pub(super) fn is_no_wrap_add(
        &self,
        ranges: &Ranges,
        ty: Type,
        base: Value,
        c_val: Value,
        k: u64,
    ) -> bool {
        self.is_no_wrap_pair(ranges, ty, base, c_val, k)
            || ty
                .unsigned_max()
                .checked_sub(k)
                .is_some_and(|limit| self.reaches_upper_at_most(ranges, ty, base, limit))
    }

    pub(super) fn add_with_backprop(
        &mut self,
        func: &Function,
        ranges: &Ranges,
        value: Value,
        fact: Fact,
        depth: u8,
    ) {
        if !self.add(ranges, value, fact) {
            return;
        }
        let merged = self.fact(ranges, value);
        if depth >= 3 || merged.lo > merged.hi {
            return;
        }
        let ty = func.ty(value);
        if !ty.is_small_int() {
            return;
        }
        let max = ty.unsigned_max();
        if merged.lo == 0 && merged.hi == max {
            return;
        }
        match ranges.op(func, value) {
            Some(&Op::Convert(Convert::Uextend, inner)) if func.ty(inner).is_small_int() => {
                let imax = func.ty(inner).unsigned_max();
                if merged.lo <= imax {
                    self.add_with_backprop(
                        func,
                        ranges,
                        inner,
                        Fact::range(merged.lo, merged.hi.min(imax)),
                        depth + 1,
                    );
                }
            }
            Some(&Op::Binary(Binary::Isub, a, b)) => {
                let fb = self.fact(ranges, b);
                if fb.lo <= fb.hi && fb.hi.checked_add(merged.hi).is_some_and(|bh| bh <= max) {
                    self.add_with_backprop(
                        func,
                        ranges,
                        a,
                        Fact::range(fb.lo + merged.lo, fb.hi + merged.hi),
                        depth + 1,
                    );
                }
                let fa = self.fact(ranges, a);
                if fa.lo <= fa.hi && merged.hi <= fa.lo {
                    self.add_with_backprop(
                        func,
                        ranges,
                        b,
                        Fact::range(fa.lo - merged.hi, fa.hi - merged.lo),
                        depth + 1,
                    );
                }
            }
            Some(&Op::Binary(Binary::Iadd, a, b)) => {
                for (var, k_val) in [(a, b), (b, a)] {
                    let Some(k) = self.fact(ranges, k_val).exact() else {
                        continue;
                    };
                    if merged.lo >= k {
                        self.add_with_backprop(
                            func,
                            ranges,
                            var,
                            Fact::range(merged.lo - k, merged.hi - k),
                            depth + 1,
                        );
                    } else if merged.hi < k {
                        let c = (max - k) + 1;
                        if c.checked_add(merged.hi).is_some_and(|ch| ch <= max) {
                            self.add_with_backprop(
                                func,
                                ranges,
                                var,
                                Fact::range(c + merged.lo, c + merged.hi),
                                depth + 1,
                            );
                        }
                    } else if self.is_no_wrap_add(ranges, ty, var, k_val, k) && merged.hi >= k {
                        self.add_with_backprop(
                            func,
                            ranges,
                            var,
                            Fact::range(merged.lo.saturating_sub(k), merged.hi - k),
                            depth + 1,
                        );
                    }
                }
            }
            Some(&Op::Select(cond, a, b)) => {
                self.backprop_select(func, ranges, &merged, (cond, a, b), depth)
            }
            _ => {}
        }
    }

    fn backprop_select(
        &mut self,
        func: &Function,
        ranges: &Ranges,
        merged: &Fact,
        (cond, a, b): (Value, Value, Value),
        depth: u8,
    ) {
        let fc = self.fact(ranges, cond);
        let a_fit = self.fact(ranges, a).meet(merged);
        let b_fit = self.fact(ranges, b).meet(merged);
        let (can_a, can_b) = (fc.hi != 0 && valid(&a_fit), fc.admits(0) && valid(&b_fit));
        let cty = func.ty(cond);
        match (can_a, can_b) {
            (true, false) => {
                self.add_with_backprop(func, ranges, a, a_fit, depth + 1);
                if cty.is_small_int() {
                    self.add_with_backprop(
                        func,
                        ranges,
                        cond,
                        Fact::range(1, cty.unsigned_max()),
                        depth + 1,
                    );
                }
            }
            (false, true) => {
                self.add_with_backprop(func, ranges, b, b_fit, depth + 1);
                if cty.is_small_int() {
                    self.add_with_backprop(func, ranges, cond, Fact::range(0, 0), depth + 1);
                }
            }
            _ => {}
        }
    }

    /// Everything known about `value` here, with its definition evaluated again on what the path knows of its operands.
    pub(super) fn refined_fact(
        &self,
        func: &Function,
        ranges: &Ranges,
        value: Value,
        depth: u8,
    ) -> Fact {
        if self.is_empty() {
            return ranges.of(value);
        }
        let fact = self.fact(ranges, value);
        if fact.exact().is_some() {
            return fact;
        }
        let ty = func.ty(value);
        let Some(op) = ranges.op(func, value).filter(|op| {
            depth < 3
                && ty.is_small_int()
                && matches!(
                    op,
                    Op::Binary(..)
                        | Op::Unary(..)
                        | Op::Convert(..)
                        | Op::Select(..)
                        | Op::Icmp(..)
                        | Op::Fits(..)
                )
        }) else {
            return fact;
        };
        let memo: RefCell<[Option<(Value, Fact)>; OPERAND_MEMO]> =
            RefCell::new(std::array::from_fn(|_| None));
        let operand = |inner: Value| {
            if let Some((_, known)) = memo.borrow().iter().flatten().find(|(at, _)| *at == inner) {
                return known.clone();
            }
            let known = Some(self.refined_fact(func, ranges, inner, depth + 1))
                .filter(|known| known.lo <= known.hi)
                .unwrap_or_else(|| ranges.of(inner));
            if let Some(slot) = memo.borrow_mut().iter_mut().find(|slot| slot.is_none()) {
                *slot = Some((inner, known.clone()));
            }
            known
        };
        let fact = fact.meet(&transfer(func, ranges, op, ty, &operand));
        let sum = match *op {
            Op::Binary(Binary::Iadd, a, b) if self.has_no_wrap_add(a, b) => {
                unwrapped(Binary::Iadd, ty, &operand(a), &operand(b))
            }
            _ => None,
        };
        match sum {
            Some(sum) => fact.meet(&sum),
            None => fact,
        }
    }

    fn iadd_chain(&self, func: &Function, ranges: &Ranges, val: Value, ty: Type) -> Chain {
        let max = ty.unsigned_max();
        let mut out = [(val, val, 0_u64, 0_u64); CHAIN_STEPS];
        let mut len = 0;
        let (mut cur, mut acc) = (val, 0_u64);
        while len < CHAIN_STEPS {
            let Some(&Op::Binary(Binary::Iadd, p, q)) = ranges.op(func, cur) else {
                break;
            };
            let Some((base, c_val, k)) = [(p, q), (q, p)]
                .into_iter()
                .find_map(|(b, c)| self.exact(ranges, c).map(|k| (b, c, k)))
            else {
                break;
            };
            let Some(next_acc) = acc.checked_add(k).filter(|&s| s <= max) else {
                break;
            };
            out[len] = (base, c_val, k, next_acc);
            len += 1;
            cur = base;
            acc = next_acc;
        }
        (out, len)
    }

    fn add_const_chain(
        &self,
        func: &Function,
        ranges: &Ranges,
        val: Value,
        ty: Type,
    ) -> ([(Value, u64); CHAIN_STEPS + 1], usize) {
        let (steps, len) = self.iadd_chain(func, ranges, val, ty);
        let mut out = [(val, 0_u64); CHAIN_STEPS + 1];
        for (slot, &(base, _, _, acc)) in out[1..].iter_mut().zip(&steps[..len]) {
            *slot = (base, acc);
        }
        (out, len + 1)
    }

    fn non_wrap_iadd_chain(&self, func: &Function, ranges: &Ranges, val: Value, ty: Type) -> Steps {
        let max = ty.unsigned_max();
        let (steps, len) = self.iadd_chain(func, ranges, val, ty);
        let mut out = [(val, 0_u64); CHAIN_STEPS];
        let (mut kept, mut all_steps) = (0, true);
        for (step, &(base, c_val, k, next_acc)) in steps[..len].iter().enumerate() {
            let step_ok = self.is_no_wrap_add(ranges, ty, base, c_val, k);
            all_steps &= step_ok;
            let total_ok = if step == 0 {
                step_ok
            } else {
                all_steps
                    || max
                        .checked_sub(next_acc)
                        .is_some_and(|limit| self.reaches_upper_at_most(ranges, ty, base, limit))
            };
            if total_ok {
                out[kept] = (base, next_acc);
                kept += 1;
            }
        }
        (out, kept)
    }

    fn min_reachable_hi(&self, ranges: &Ranges, ty: Type, start: Value) -> u64 {
        let mut best = self.bounds(ranges, start).1;
        if !self.steps_from(ty, start, UNSIGNED) {
            return best;
        }
        self.walk(ty, start, UNSIGNED, |next, next_strict| {
            let nhi = self.bounds(ranges, next).1;
            best = best.min(if next_strict {
                nhi.saturating_sub(1)
            } else {
                nhi
            });
            false
        });
        best
    }

    pub(super) fn upper_bound(
        &self,
        func: &Function,
        ranges: &Ranges,
        ty: Type,
        x: Value,
        depth: u8,
    ) -> u64 {
        let max = ty.unsigned_max();
        let mut hi = self.refined_fact(func, ranges, x, 0).hi;
        if self.rels().is_empty() {
            return hi;
        }
        hi = hi.min(self.min_reachable_hi(ranges, ty, x));
        if depth < 2
            && let Some(&Op::Binary(Binary::Iadd, p, q)) = ranges.op(func, x)
        {
            for (base, c_val) in [(p, q), (q, p)] {
                if let Some(k) = self.exact(ranges, c_val) {
                    let base_hi = self.upper_bound(func, ranges, ty, base, depth + 1);
                    if let Some(sum) = base_hi.checked_add(k).filter(|&s| s <= max) {
                        hi = hi.min(sum);
                    } else if self.is_no_wrap_pair(ranges, ty, base, c_val, k) {
                        hi = hi.min(base_hi.min(max - k) + k);
                    }
                }
            }
        }
        let mut from_x = None;
        let mut m = self.kind_mask(UNSIGNED);
        while m != 0 {
            let r = self.rels()[m.trailing_zeros() as usize];
            m &= m - 1;
            if r.ty != ty {
                continue;
            }
            let pairs = match r.kind {
                RelKind::Ult => [Some((r.lhs, r.rhs, 1_u64)), None],
                RelKind::Ule => [Some((r.lhs, r.rhs, 0_u64)), None],
                RelKind::Eq => [Some((r.lhs, r.rhs, 0_u64)), Some((r.rhs, r.lhs, 0_u64))],
                _ => [None, None],
            };
            for (lhs, rhs, extra) in pairs.into_iter().flatten() {
                if !is_iadd(func, ranges, lhs) {
                    continue;
                }
                let mut rhs_hi = None;
                let (steps, len) = self.non_wrap_iadd_chain(func, ranges, lhs, ty);
                for &(s_base, k) in &steps[..len] {
                    if self.reaches_or_eq(ty, x, s_base, &mut from_x) {
                        let rhi =
                            *rhs_hi.get_or_insert_with(|| self.min_reachable_hi(ranges, ty, rhs));
                        if let Some(bound) = k.checked_add(extra).and_then(|d| rhi.checked_sub(d)) {
                            hi = hi.min(bound);
                        }
                    }
                }
            }
        }
        hi
    }

    fn reaches_or_eq(&self, ty: Type, from: Value, to: Value, cache: &mut Option<Reached>) -> bool {
        from == to
            || self.reaches_in(
                *cache.get_or_insert_with(|| self.reached(ty, from, UNSIGNED)),
                to,
            )
    }

    fn proves_direct_add_rel(
        &self,
        ty: Type,
        a_forms: &[(Value, u64)],
        b_steps: &[(Value, u64)],
        strict: bool,
    ) -> bool {
        let multi = a_forms.len() > 1;
        if b_steps.is_empty() || (!multi && !b_steps.iter().any(|&(_, k)| k > 0)) {
            return false;
        }
        for &(a_base, c) in a_forms {
            let mut from_a = None;
            for &(b_base, k) in b_steps {
                let ok_k = c <= k && !(strict && c == k);
                if ok_k && self.reaches_or_eq(ty, a_base, b_base, &mut from_a) {
                    return true;
                }
            }
        }
        false
    }

    fn matches_upper_term(
        &self,
        q: AddQuery,
        (a_base, c): (Value, u64),
        (s, s_base, k): (Value, Value, u64),
        s_to_b: RevReach,
        from_a: &mut Option<Reached>,
    ) -> bool {
        let require_strict = if c <= k {
            q.strict && c == k
        } else if !q.strict && k.checked_add(1) == Some(c) {
            true
        } else {
            return false;
        };
        (s == q.b || q.into_b)
            && self.reaches_or_eq(q.ty, a_base, s_base, from_a)
            && if s == q.b {
                !require_strict
            } else if !require_strict {
                true
            } else {
                match s_to_b {
                    RevReach::Strict => true,
                    RevReach::Weak | RevReach::No => false,
                    RevReach::Unknown => self.reaches(q.ty, s, q.b, UNSIGNED, true),
                }
            }
    }

    fn proves_upper_add_rel(
        &self,
        func: &Function,
        ranges: &Ranges,
        q: AddQuery,
        a_forms: &[(Value, u64)],
        b_steps: &[(Value, u64)],
    ) -> bool {
        let mut from_a: [Option<Reached>; CHAIN_STEPS + 1] = [None; CHAIN_STEPS + 1];
        for (ai, &a_form) in a_forms.iter().enumerate() {
            if b_steps.iter().any(|&(b_base, k)| {
                self.matches_upper_term(
                    q,
                    a_form,
                    (q.b, b_base, k),
                    RevReach::Weak,
                    &mut from_a[ai],
                )
            }) {
                return true;
            }
        }
        if !q.into_b {
            return false;
        }
        let multi = a_forms.len() > 1;
        let mut uppers = self.uppers.0.borrow_mut();
        let (values, add_mask) =
            uppers.of(func, ranges, self.rels(), self.kind_mask(UNSIGNED), q.ty);
        if !multi && add_mask == 0 {
            return false;
        }
        let rev = self.reached_into(q.ty, q.b, UNSIGNED);
        if rev.is_empty() && !multi {
            return false;
        }
        let mut check_entry = |entry: &mut (Value, bool, Option<Steps>)| -> bool {
            let (s, s_is_add) = (entry.0, entry.1);
            if !multi && (!s_is_add || s == q.b) {
                return false;
            }
            let s_to_b = if s == q.b {
                RevReach::Weak
            } else {
                let r = rev.get(s);
                match r {
                    RevReach::No => return false,
                    RevReach::Unknown if !self.reaches(q.ty, s, q.b, UNSIGNED, false) => {
                        return false;
                    }
                    _ => r,
                }
            };
            if s_is_add && s != q.b {
                entry
                    .2
                    .get_or_insert_with(|| self.non_wrap_iadd_chain(func, ranges, s, q.ty));
            }
            let st_slice: &[(Value, u64)] = match &entry.2 {
                Some((st, slen)) if s_is_add && s != q.b => &st[..*slen],
                _ => &[],
            };
            a_forms.iter().enumerate().any(|(ai, &a_form)| {
                (multi && self.matches_upper_term(q, a_form, (s, s, 0), s_to_b, &mut from_a[ai]))
                    || st_slice.iter().any(|&(s_base, k)| {
                        self.matches_upper_term(q, a_form, (s, s_base, k), s_to_b, &mut from_a[ai])
                    })
            })
        };
        if !multi {
            let mut m = add_mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                if check_entry(&mut values[idx]) {
                    return true;
                }
            }
            return false;
        }
        values.iter_mut().any(check_entry)
    }

    pub(super) fn proves_add_rel(
        &self,
        func: &Function,
        ranges: &Ranges,
        ty: Type,
        a: Value,
        b: Value,
        strict: bool,
    ) -> bool {
        let b_is_add = is_iadd(func, ranges, b);
        let has_u = self
            .has_rel_kind(kind_bit(RelKind::Ult) | kind_bit(RelKind::Ule) | kind_bit(RelKind::Eq));
        if !has_u && !b_is_add {
            return false;
        }
        let into_b = has_u && self.steps_into(ty, b, UNSIGNED);
        if !b_is_add && !into_b {
            return false;
        }
        let a_is_add = is_iadd(func, ranges, a);
        let (forms, len) = if a_is_add {
            self.add_const_chain(func, ranges, a, ty)
        } else {
            ([(a, 0); CHAIN_STEPS + 1], 1)
        };
        let a_forms = &forms[..len];
        let multi = a_forms.len() > 1;
        let (b_steps, b_len) = if b_is_add {
            self.non_wrap_iadd_chain(func, ranges, b, ty)
        } else {
            ([(b, 0); CHAIN_STEPS], 0)
        };
        if has_u && (multi || into_b) {
            let q = AddQuery {
                ty,
                b,
                into_b,
                strict,
            };
            self.proves_upper_add_rel(func, ranges, q, a_forms, &b_steps[..b_len])
        } else {
            self.proves_direct_add_rel(ty, a_forms, &b_steps[..b_len], strict)
        }
    }
}
