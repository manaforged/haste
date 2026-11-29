use anyhow::Result;
use rustc_hash::FxHashSet as HashSet;

use crate::body::sig::{GenericKind, Signature};
use crate::body::{Args, Bound, Expr, ExprId, GenericArg, Ty as AstTy, TyId};
use crate::lower::is_freeze_ty;
use crate::names::ItemRef;
use crate::outline::item::ItemKind;
use crate::outline::source::Source;
use crate::sema::infer::{Coercion, Res};
use crate::sema::ty::{Kind, Ty};

use super::super::calls::lifetimes::collect_ty_lifetimes;
use super::super::calls::{
    Lifetimes, lifetime_outlives, pred_matches_name, recv_is_by_ref, ty_shares_name,
};
use super::super::places::Place;
use super::super::propagate::{BorrowSource, unwrap_container_loans};
use super::super::{Checker, State};
use super::is_temp_target;

impl Checker<'_, '_> {
    pub(in super::super) fn attach_method_arg_sources(
        &mut self,
        expr: ExprId,
        receiver: ExprId,
        param_ids: &[u32],
        pre_arg_sources: &[Vec<BorrowSource>],
        recv_mut: bool,
        (sig, fn_item): (Option<&Signature>, Option<ItemRef>),
        state: &mut State,
    ) -> Result<()> {
        let Some((targets, recv_ty, recv_interior_mut)) =
            self.method_recv_targets(expr, receiver, recv_mut, sig, state)
        else {
            return Ok(());
        };
        let fn_item = fn_item.or_else(|| match self.typed.res.get(&expr).copied() {
            Some(Res::Fn(item, _)) => Some(item),
            _ => None,
        });
        let keep_env = self.ty_holds_closure(recv_ty);
        let mut self_lts = Lifetimes::default();
        if let Some(item) = fn_item
            && let Some(block) = self.cx.owner_impl(item)
            && let Ok(hdr) = self.cx.impl_header(block)
        {
            let impl_src = &self.cx.impl_file(block).source;
            collect_ty_lifetimes(&hdr.body, impl_src, hdr.self_ty, &mut self_lts);
        }
        let mut all_sources = Vec::new();
        for (idx, &id) in param_ids.iter().enumerate() {
            let arg = ExprId(id);
            let arg_ty = self.expr_ty(arg);
            if arg_ty != Ty::NONE && !self.ty_holds_borrow(arg_ty) {
                if recv_interior_mut
                    && let Some(src_local) = self.expr_plain_local(arg)
                    && let Some(s) = sig
                    && let Some(&(_, param_ty)) = s.params.get(idx)
                    && let Some(item) = fn_item
                    && self.interior_arg_shares_self(s, item, param_ty, &self_lts)
                {
                    for p in &targets {
                        self.check_local_place_fits_target(arg, p, src_local, state)?;
                    }
                }
                continue;
            }
            for (param_ty_opt, ae, use_pre) in self.method_arg_pairs(sig, idx, arg) {
                let ae_ty = self.expr_ty(ae);
                if ae_ty != Ty::NONE && !self.ty_holds_borrow(ae_ty) {
                    if recv_interior_mut && let Some(src_local) = self.expr_plain_local(ae) {
                        for p in &targets {
                            self.check_local_place_fits_target(ae, p, src_local, state)?;
                        }
                    }
                    continue;
                }
                let mut is_fresh_ref = false;
                let mut param_ty_info: Option<(ItemRef, TyId)> = None;
                let consumes_iter =
                    sig.zip(fn_item)
                        .zip(param_ty_opt)
                        .is_some_and(|((s, item), pt)| {
                            self.param_consumes_iter(s, item, pt, &self_lts)
                        });
                let mut arg_keep_env = keep_env
                    || (ae_ty != Ty::NONE && !self.ty_holds_closure(ae_ty) && !consumes_iter);
                if let Some(s) = sig
                    && let Some(item) = fn_item
                    && let Some(param_ty) = param_ty_opt
                {
                    let (fresh_ref, bounds_keep_env, shares_self) =
                        self.param_ties_to_self(s, item, param_ty, &self_lts);
                    is_fresh_ref = fresh_ref;
                    if !bounds_keep_env {
                        arg_keep_env = false;
                    }
                    if !shares_self {
                        continue;
                    }
                    if recv_interior_mut && let Some(src_local) = self.expr_plain_local(ae) {
                        for p in &targets {
                            self.check_local_place_fits_target(ae, p, src_local, state)?;
                        }
                    }
                    param_ty_info = Some((item, param_ty));
                }
                let mut arg_sources = if let Some((item, param_ty)) = param_ty_info
                    && let Some(s) = sig
                    && let Some(filtered) =
                        self.matching_adt_arg_sources(expr, ae, s, item, param_ty, &self_lts, state)
                {
                    filtered
                } else {
                    let pre = pre_arg_sources.get(idx).filter(|_| use_pre);
                    self.fallback_arg_sources(expr, ae, is_fresh_ref, pre, state)
                };
                if !arg_keep_env {
                    arg_sources.retain(|s| !s.env_only);
                }
                for s in self.unwrap_collection_arg_sources(ae, ae_ty, recv_ty, arg_sources, state)
                {
                    if !s.env_only || arg_keep_env {
                        all_sources.push(s);
                    }
                }
            }
        }
        for p in &targets {
            if !all_sources.is_empty() {
                state.set_tuple_sources(p.local, None);
            }
            self.propagate_assign_sources(p, &all_sources, state)?;
        }
        Ok(())
    }

    fn method_recv_targets(
        &mut self,
        expr: ExprId,
        receiver: ExprId,
        recv_mut: bool,
        sig: Option<&Signature>,
        state: &State,
    ) -> Option<(Vec<Place>, Ty, bool)> {
        let self_ty = self.method_self_ty(expr, receiver, sig);
        if let Some(mut p) = self.root_place(receiver) {
            let recv_ty = if self_ty != Ty::NONE {
                self_ty
            } else {
                self.local_ty(p.local)
            };
            let recv_interior_mut = self.ty_has_borrow_interior_mut(recv_ty);
            let adjust = self.typed.adjusts.get(&expr).copied();
            let derefs = adjust.map_or(0, |a| a.derefs);
            let recv_expr_ty = self.expr_ty(receiver);
            if derefs > 0 {
                self.apply_deref_steps(expr, recv_expr_ty, derefs, &mut p);
            } else if adjust.and_then(|a| a.autoref).is_none()
                && (self.is_mut_ref_ty(recv_expr_ty)
                    || (self.is_ref_ty(recv_expr_ty) && recv_interior_mut))
                && sig.is_some_and(recv_is_by_ref)
            {
                self.apply_deref_steps(expr, recv_expr_ty, 1, &mut p);
            }
            if (!recv_mut && !self.ty_holds_closure(recv_ty) && !recv_interior_mut)
                || (!self.ty_holds_borrow(recv_ty) && !recv_interior_mut)
            {
                return None;
            }
            return Some((vec![p], recv_ty, recv_interior_mut));
        }
        if self_ty == Ty::NONE {
            return None;
        }
        let recv_interior_mut = self.ty_has_borrow_interior_mut(self_ty);
        if (!recv_mut && !recv_interior_mut)
            || (!self.ty_holds_borrow(self_ty) && !recv_interior_mut)
        {
            return None;
        }
        let mut places = Vec::new();
        for s in self.expr_borrow_sources(receiver, state) {
            if (s.mutable || recv_interior_mut)
                && super::is_temp_target(s.target).is_none()
                && !places.iter().any(|p: &Place| p.local == s.target)
            {
                places.push(Place {
                    local: s.target,
                    through_ref: s.through_ref,
                    through_deref: false,
                    mut_ref_root: false,
                    behind_shared: false,
                    reborrows_shared_field: false,
                    raw_ptr_prefix: None,
                    steps: Vec::new(),
                });
            }
        }
        (!places.is_empty()).then_some((places, self_ty, recv_interior_mut))
    }

    fn interior_arg_shares_self(
        &self,
        s: &Signature,
        item: ItemRef,
        param_ty: TyId,
        self_lts: &Lifetimes<'_>,
    ) -> bool {
        let sig_src = self.cx.item(item).0;
        let mut p_lts = Lifetimes::default();
        collect_ty_lifetimes(&s.body, sig_src, param_ty, &mut p_lts);
        p_lts.named.iter().any(|n| self_lts.named.contains(n))
            || ty_shares_name(&s.body, sig_src, param_ty, &self_lts.names)
            || self.generic_param_ties_to_self(s, sig_src, &p_lts, self_lts)
    }

    fn method_arg_pairs(
        &self,
        sig: Option<&Signature>,
        idx: usize,
        arg: ExprId,
    ) -> Vec<(Option<TyId>, ExprId, bool)> {
        let Some(s) = sig else {
            return vec![(None, arg, true)];
        };
        let Some(&(_, param_ty)) = s.params.get(idx) else {
            return vec![(None, arg, true)];
        };
        match (s.body.ty(param_ty), *self.body.expr(arg)) {
            (AstTy::Tuple(ptys), Expr::Tuple(aexprs)) if ptys.len == aexprs.len => s
                .body
                .list(*ptys)
                .iter()
                .zip(self.body.list(aexprs))
                .map(|(&pt, &ae)| (Some(TyId(pt)), ExprId(ae), false))
                .collect(),
            _ => vec![(Some(param_ty), arg, true)],
        }
    }

    fn param_ties_to_self(
        &self,
        s: &Signature,
        item: ItemRef,
        param_ty: TyId,
        self_lts: &Lifetimes<'_>,
    ) -> (bool, bool, bool) {
        let (sig_src, _) = self.cx.item(item);
        let mut p_lts = Lifetimes::default();
        collect_ty_lifetimes(&s.body, sig_src, param_ty, &mut p_lts);
        let fresh_ref = match *s.body.ty(param_ty) {
            AstTy::Ref { lifetime: None, .. } => true,
            AstTy::Ref {
                lifetime: Some(lt), ..
            } => {
                let lt_name = sig_src.text(lt);
                lt_name != "'static"
                    && !self_lts.named.contains(&lt_name)
                    && s.generics
                        .iter()
                        .any(|g| g.kind == GenericKind::Lifetime && sig_src.text(g.name) == lt_name)
                    && !lifetime_outlives(s, sig_src, lt_name, "'static")
                    && !self_lts
                        .named
                        .iter()
                        .any(|&s_lt| lifetime_outlives(s, sig_src, lt_name, s_lt))
            }
            _ => false,
        };
        let mut bounds_keep_env = true;
        if let AstTy::ImplTrait(_, bounds) = *s.body.ty(param_ty) {
            bounds_keep_env = s.body.list(bounds).iter().any(|&b| {
                matches!(s.body.bounds[b as usize], Bound::Lifetime(lt)
                    if self_lts.named.contains(&sig_src.text(lt))
                        || sig_src.text(lt) == "'static")
            });
        }
        let shares_self = p_lts.named.iter().any(|n| self_lts.named.contains(n))
            || (!fresh_ref && ty_shares_name(&s.body, sig_src, param_ty, &self_lts.names))
            || self.generic_param_ties_to_self(s, sig_src, &p_lts, self_lts);
        (fresh_ref, bounds_keep_env, shares_self)
    }

    fn param_consumes_iter(
        &self,
        s: &Signature,
        item: ItemRef,
        param_ty: TyId,
        self_lts: &Lifetimes<'_>,
    ) -> bool {
        let (sig_src, _) = self.cx.item(item);
        let bound_is_iter = |b_id: u32| -> bool {
            let Bound::Trait { path, .. } = s.body.bounds[b_id as usize] else {
                return false;
            };
            s.body
                .list(s.body.path(path).segments)
                .last()
                .is_some_and(|&seg| {
                    matches!(
                        sig_src.text(s.body.segments[seg as usize].name),
                        "IntoIterator" | "Iterator"
                    )
                })
        };
        match *s.body.ty(param_ty) {
            AstTy::ImplTrait(_, bounds) => s.body.list(bounds).iter().copied().any(bound_is_iter),
            AstTy::Path(pid) => {
                let segs = s.body.list(s.body.path(pid).segments);
                if s.body.path(pid).qself.is_some() || segs.len() != 1 {
                    return false;
                }
                let name = sig_src.text(s.body.segments[segs[0] as usize].name);
                if self_lts.names.contains(&name) {
                    return false;
                }
                s.generics.iter().any(|g| {
                    g.kind == GenericKind::Type
                        && sig_src.text(g.name) == name
                        && s.body.list(g.bounds).iter().copied().any(bound_is_iter)
                }) || s.predicates.iter().any(|pred| {
                    pred.ty.is_some_and(|t| {
                        matches!(*s.body.ty(t), AstTy::Path(tp) if {
                            let psegs = s.body.list(s.body.path(tp).segments);
                            s.body.path(tp).qself.is_none()
                                && psegs.len() == 1
                                && sig_src.text(s.body.segments[psegs[0] as usize].name) == name
                        })
                    }) && s.body.list(pred.bounds).iter().copied().any(bound_is_iter)
                })
            }
            _ => false,
        }
    }

    fn fallback_arg_sources(
        &mut self,
        expr: ExprId,
        ae: ExprId,
        is_fresh_ref: bool,
        pre: Option<&Vec<BorrowSource>>,
        state: &State,
    ) -> Vec<BorrowSource> {
        if is_fresh_ref {
            self.copied_arg_borrow_sources(expr, ae, state)
        } else if let Some(pre) = pre {
            pre.clone()
        } else {
            self.expr_borrow_sources(ae, state)
        }
    }

    fn matching_adt_arg_sources(
        &mut self,
        call_expr: ExprId,
        arg: ExprId,
        sig: &Signature,
        fn_item: ItemRef,
        param_ty: TyId,
        self_lts: &Lifetimes<'_>,
        state: &State,
    ) -> Option<Vec<BorrowSource>> {
        if self_lts.named.is_empty() {
            return None;
        }
        let inner_param = match *sig.body.ty(param_ty) {
            AstTy::Ref {
                lifetime: None,
                ty: inner,
                ..
            } => inner,
            _ => param_ty,
        };
        let AstTy::Path(path_id) = *sig.body.ty(inner_param) else {
            return None;
        };
        let sig_src = self.cx.item(fn_item).0;
        let last_seg = *sig.body.list(sig.body.path(path_id).segments).last()?;
        let seg_name = sig_src.text(sig.body.segments[last_seg as usize].name);
        let Some(Args::Angle(angle)) = sig.body.segments[last_seg as usize].args else {
            return None;
        };
        let mut arg_lts = Vec::new();
        for &a in sig.body.list(angle) {
            match sig.body.args[a as usize] {
                GenericArg::Lifetime(lt) => arg_lts.push(sig_src.text(lt)),
                GenericArg::Ty(t) | GenericArg::Binding { ty: t, .. } => {
                    let mut t_lts = Lifetimes::default();
                    collect_ty_lifetimes(&sig.body, sig_src, t, &mut t_lts);
                    if t_lts.has_elided || !t_lts.named.is_empty() {
                        return None;
                    }
                }
                _ => {}
            }
        }
        if arg_lts.len() < 2
            || !arg_lts.iter().any(|&n| {
                !self_lts
                    .named
                    .iter()
                    .any(|&s_lt| n == s_lt || lifetime_outlives(sig, sig_src, n, s_lt))
            })
        {
            return None;
        }
        let val_expr = match *self.body.expr(self.unwrap_parens(arg)) {
            Expr::Ref {
                raw: false,
                expr: inner,
                ..
            } => self.unwrap_parens(inner),
            _ => self.unwrap_parens(arg),
        };
        let (struct_expr, is_inline) = match *self.body.expr(val_expr) {
            Expr::Struct { base: None, .. } => (val_expr, true),
            _ => {
                let local = self.expr_plain_local(val_expr)?;
                let mut site = None;
                for l in state.loans.iter().filter(|l| l.holder == Some(local)) {
                    let s = l.site?;
                    if site.is_some_and(|prev| prev != s) {
                        return None;
                    }
                    site = Some(s);
                }
                let s = site?;
                matches!(*self.body.expr(s), Expr::Struct { base: None, .. })
                    .then_some((s, false))?
            }
        };
        let Kind::Adt(adt_item, _) = *self.cx.types.kind(self.expr_ty(struct_expr)) else {
            return None;
        };
        if self.cx.name(adt_item) != seg_name
            || self.cx.file(fn_item).items.items.iter().any(|it| {
                it.kind == ItemKind::Type
                    && it
                        .name
                        .is_some_and(|n| self.cx.file(fn_item).source.text(n) == seg_name)
            })
        {
            return None;
        }
        let def = self.cx.adt_def(adt_item).ok()?;
        if def.variants.len() != 1
            || !def.generics.predicates.is_empty()
            || def
                .generics
                .params
                .iter()
                .any(|g| g.kind == GenericKind::Lifetime && g.bounds.len > 0)
        {
            return None;
        }
        let var = &def.variants[0];
        let adt_src = &self.cx.file(adt_item).source;
        let def_lts: Vec<&str> = def
            .generics
            .params
            .iter()
            .filter(|g| g.kind == GenericKind::Lifetime)
            .map(|g| adt_src.text(g.name))
            .collect();
        let def_ty_params: Vec<&str> = def
            .generics
            .params
            .iter()
            .filter(|g| g.kind == GenericKind::Type)
            .map(|g| adt_src.text(g.name))
            .collect();
        if def_lts.len() != arg_lts.len() {
            return None;
        }
        let shared_def_lts: Vec<&str> = def_lts
            .iter()
            .zip(&arg_lts)
            .filter(|(_, arg_lt)| {
                self_lts
                    .named
                    .iter()
                    .any(|&s_lt| **arg_lt == s_lt || lifetime_outlives(sig, sig_src, arg_lt, s_lt))
            })
            .map(|(&def_lt, _)| def_lt)
            .collect();
        let Expr::Struct { fields, .. } = *self.body.expr(struct_expr) else {
            return None;
        };
        let field_ids: Vec<u32> = self.body.list(fields).to_vec();
        let mut out = Vec::new();
        for id in field_ids {
            let field_expr = self.body.fields[id as usize];
            let fname = self.src.text(field_expr.name);
            let fdef = var
                .fields
                .iter()
                .find(|f| f.name.is_some_and(|n| adt_src.text(n) == fname))?;
            let mut f_lts = Lifetimes::default();
            collect_ty_lifetimes(&def.body, adt_src, fdef.ty, &mut f_lts);
            if f_lts.names.iter().any(|n| def_ty_params.contains(n)) {
                return None;
            }
            if !f_lts.named.iter().any(|n| shared_def_lts.contains(n)) {
                continue;
            }
            if !is_inline {
                let mut used = HashSet::default();
                self.collect_live_expr(field_expr.value, &mut used);
                for local in used {
                    if self.mutable.get(local as usize).copied().unwrap_or(true)
                        || !is_freeze_ty(self.cx, self.local_ty(local), 0)
                    {
                        return None;
                    }
                }
            }
            let outer_non_shared_ref = matches!(
                *def.body.ty(fdef.ty),
                AstTy::Ref {
                    lifetime: Some(lt),
                    ..
                } if !shared_def_lts.contains(&adt_src.text(lt))
            );
            if outer_non_shared_ref {
                out.extend(self.copied_arg_borrow_sources(call_expr, field_expr.value, state));
            } else {
                out.extend(self.expr_borrow_sources(field_expr.value, state));
            }
        }
        Some(out)
    }

    fn unwrap_collection_arg_sources(
        &mut self,
        arg: ExprId,
        arg_ty: Ty,
        recv_ty: Ty,
        sources: Vec<BorrowSource>,
        state: &State,
    ) -> Vec<BorrowSource> {
        if arg_ty == Ty::NONE || recv_ty == Ty::NONE || sources.is_empty() {
            return sources;
        }
        let Kind::Ref(_, inner) = *self.cx.types.kind(arg_ty) else {
            return sources;
        };
        let inner_elems: Vec<Ty> = match *self.cx.types.kind(inner) {
            Kind::Slice(e) | Kind::Array(e, _) => vec![e],
            Kind::Adt(_, args) => self.cx.types.substs(args).to_vec(),
            _ => return sources,
        };
        let Kind::Adt(recv_item, recv_args) = *self.cx.types.kind(recv_ty) else {
            return sources;
        };
        let recv_substs = self.cx.types.substs(recv_args).to_vec();
        let coerced_target = match self.typed.coercions.get(&arg).map(Coercion::leaf) {
            Some(Coercion::Deref(_, to)) => Some(*to),
            Some(Coercion::Vtable(v)) => Some(v.object),
            Some(Coercion::Len(_)) => match *self.cx.types.kind(inner) {
                Kind::Array(elem, _) => Some(self.cx.types.intern(Kind::Slice(elem))),
                _ => None,
            },
            _ => None,
        };
        if inner_elems.is_empty()
            || recv_substs.is_empty()
            || self.cx.adt_def(recv_item).is_ok_and(|def| {
                def.generics
                    .params
                    .iter()
                    .any(|g| g.kind == GenericKind::Lifetime)
            })
            || recv_substs
                .iter()
                .any(|&t| self.ty_contains_ref_to(t, inner, coerced_target, &inner_elems))
        {
            return sources;
        }
        let mut unwrapped = arg;
        while let Expr::Paren(e) = *self.body.expr(unwrapped) {
            unwrapped = e;
        }
        let container_local = match *self.body.expr(unwrapped) {
            Expr::Ref { expr: inner_e, .. } => self.root_place(inner_e).map(|p| p.local),
            _ => self.root_place(unwrapped).and_then(|p| {
                state
                    .loans
                    .iter()
                    .find(|l| l.holder == Some(p.local) && !self.is_ref_ty(self.local_ty(l.target)))
                    .map(|l| l.target)
            }),
        };
        unwrap_container_loans(sources, state, |s| {
            is_temp_target(s.target).is_some() || container_local == Some(s.target)
        })
    }

    fn ty_contains_ref_to(&self, ty: Ty, container: Ty, coerced: Option<Ty>, elems: &[Ty]) -> bool {
        match *self.cx.types.kind(ty) {
            Kind::Ref(_, target) => {
                target == container || coerced == Some(target) || elems.contains(&target)
            }
            Kind::Tuple(items) | Kind::Adt(_, items) => self
                .cx
                .types
                .substs(items)
                .iter()
                .any(|&t| self.ty_contains_ref_to(t, container, coerced, elems)),
            Kind::Slice(t) | Kind::Array(t, _) | Kind::Pat(t, ..) => {
                self.ty_contains_ref_to(t, container, coerced, elems)
            }
            _ => false,
        }
    }

    pub(in super::super) fn method_self_ty(
        &self,
        expr: ExprId,
        receiver: ExprId,
        sig: Option<&Signature>,
    ) -> Ty {
        let mut cur = self.expr_ty(receiver);
        if cur == Ty::NONE {
            return Ty::NONE;
        }
        let adjust = self.typed.adjusts.get(&expr).copied();
        let derefs = adjust.map_or(0, |a| a.derefs);
        for step in 0..derefs {
            if self.typed.derefs.contains_key(&(expr, step)) {
                return Ty::NONE;
            }
            cur = self.builtin_deref_ty(cur).unwrap_or(Ty::NONE);
            if cur == Ty::NONE {
                return Ty::NONE;
            }
        }
        if adjust.and_then(|a| a.autoref).is_none()
            && sig.is_some_and(recv_is_by_ref)
            && self.is_ref_ty(cur)
        {
            cur = self.builtin_deref_ty(cur).unwrap_or(Ty::NONE);
        }
        cur
    }

    pub(in super::super) fn generic_param_ties_to_self(
        &self,
        sig: &Signature,
        src: &Source,
        p_lts: &Lifetimes<'_>,
        self_lts: &Lifetimes<'_>,
    ) -> bool {
        let bounds_tie =
            |bounds: crate::body::List| {
                let mut b_lts = Lifetimes::default();
                for &b_id in sig.body.list(bounds) {
                    if let Bound::Lifetime(lt) = sig.body.bounds[b_id as usize] {
                        let lt_name = src.text(lt);
                        if self_lts.named.iter().any(|&s_lt| {
                            lt_name == s_lt || lifetime_outlives(sig, src, lt_name, s_lt)
                        }) {
                            return true;
                        }
                    } else if let Bound::Trait { path, .. } = sig.body.bounds[b_id as usize] {
                        for &seg in sig.body.list(sig.body.path(path).segments) {
                            if let Some(Args::Angle(args)) = sig.body.segments[seg as usize].args {
                                for &a in sig.body.list(args) {
                                    match sig.body.args[a as usize] {
                                        GenericArg::Lifetime(lt) => {
                                            let lt_name = src.text(lt);
                                            if self_lts.named.iter().any(|&s_lt| {
                                                lt_name == s_lt
                                                    || lifetime_outlives(sig, src, lt_name, s_lt)
                                            }) {
                                                return true;
                                            }
                                        }
                                        GenericArg::Ty(ty) | GenericArg::Binding { ty, .. } => {
                                            collect_ty_lifetimes(&sig.body, src, ty, &mut b_lts);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                }
                b_lts.names.iter().any(|n| self_lts.names.contains(n))
                    || b_lts.named.iter().any(|n| {
                        self_lts
                            .named
                            .iter()
                            .any(|&s_lt| *n == s_lt || lifetime_outlives(sig, src, n, s_lt))
                    })
            };
        for g in &sig.generics {
            let gname = src.text(g.name);
            if !p_lts.names.contains(&gname) && !p_lts.named.contains(&gname) {
                continue;
            }
            if bounds_tie(g.bounds) {
                return true;
            }
            for pred in &sig.predicates {
                if pred_matches_name(sig, src, pred, gname) && bounds_tie(pred.bounds) {
                    return true;
                }
            }
        }
        false
    }
}
