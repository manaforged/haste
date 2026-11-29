use crate::body::sig::{GenericKind, SelfKind, Signature};
use crate::body::{Args, Body, Bound, Expr, ExprId, Ty as AstTy, TyId};
use crate::names::ItemRef;
use crate::outline::source::Source;
use crate::sema::ty::{Kind, Ty};
use anyhow::Result;
use rustc_hash::FxHashSet;

use super::super::Checker;
use super::super::propagate::BorrowSource;

use super::lifetimes::{
    Lifetimes, collect_ty_lifetimes, lifetime_outlives_in_headers, pred_matches_name,
    pred_matches_name_in,
};

#[derive(Clone, Copy)]
pub(in super::super) enum ShareTarget {
    Local(u32, Ty),
    Ret(Ty),
}

#[derive(Clone, Copy)]
enum ParamAst {
    Sig(TyId),
    SelfTy,
}

pub(in super::super) fn lifetime_outlives_in_item(
    cx: &mut crate::sema::Context<'_>,
    item: crate::names::ItemRef,
    sig: &Signature,
    src: &Source,
    a: &str,
    b: &str,
) -> bool {
    let impl_hdr = cx
        .owner_impl(item)
        .and_then(|block| cx.impl_header(block).ok().map(|hdr| (block, hdr)));
    match impl_hdr {
        Some((block, ref hdr)) => {
            let impl_src = &cx.impl_file(block).source;
            lifetime_outlives_in_headers(
                &[
                    (&sig.body, src, &sig.generics, &sig.predicates),
                    (&hdr.body, impl_src, &hdr.generics, &hdr.predicates),
                ],
                a,
                b,
            )
        }
        None => {
            lifetime_outlives_in_headers(&[(&sig.body, src, &sig.generics, &sig.predicates)], a, b)
        }
    }
}

impl super::super::Checker<'_, '_> {
    pub(in super::super) fn ty_has_non_static_param(&self, ty: Ty) -> bool {
        if !self.cx.types.has_params(ty) {
            return false;
        }
        match self.cx.types.kind(ty) {
            Kind::Param(idx) => !self.static_type_params.contains(idx),
            Kind::Ref(_, inner)
            | Kind::Ptr(_, inner)
            | Kind::Slice(inner)
            | Kind::Array(inner, _)
            | Kind::Pat(inner, ..) => self.ty_has_non_static_param(*inner),
            Kind::Adt(_, args)
            | Kind::Tuple(args)
            | Kind::FnDef(_, args)
            | Kind::Dyn(_, args, ..) => self
                .cx
                .types
                .substs(*args)
                .iter()
                .any(|&arg| self.ty_has_non_static_param(arg)),
            Kind::FnPtr(params, ret) | Kind::UnsafeFnPtr(params, ret) => {
                self.cx
                    .types
                    .substs(*params)
                    .iter()
                    .any(|&p| self.ty_has_non_static_param(p))
                    || self.ty_has_non_static_param(*ret)
            }
            Kind::Closure(parent, args, at) => {
                self.closure_has_non_static_param(*parent, *args, *at)
            }
            _ => true,
        }
    }

    pub(in super::super) fn closure_has_non_static_param(
        &self,
        parent: ItemRef,
        args: crate::sema::substs::Substs,
        at: u32,
    ) -> bool {
        if parent == self.item
            && let Some(closure) = self.typed.closures.get(&ExprId(at))
        {
            return closure
                .captures
                .iter()
                .any(|c| self.ty_has_non_static_param(self.local_ty(c.local)));
        }
        self.cx
            .types
            .substs(args)
            .iter()
            .any(|&arg| self.ty_has_non_static_param(arg))
    }

    fn collect_non_static_params(&self, ty: Ty, out: &mut Vec<u16>, allow_proj: bool) -> bool {
        if ty == Ty::NONE || (!allow_proj && self.cx.types.has_projs(ty)) {
            return false;
        }
        if !self.cx.types.has_params(ty) {
            return true;
        }
        match *self.cx.types.kind(ty) {
            Kind::Param(idx) => {
                if !self.static_type_params.contains(&idx) && !out.contains(&idx) {
                    out.push(idx);
                }
                true
            }
            Kind::Ref(_, inner)
            | Kind::Ptr(_, inner)
            | Kind::Slice(inner)
            | Kind::Array(inner, _)
            | Kind::Pat(inner, ..) => self.collect_non_static_params(inner, out, allow_proj),
            Kind::Adt(_, args) | Kind::Tuple(args) | Kind::FnDef(_, args) => self
                .cx
                .types
                .substs(args)
                .to_vec()
                .into_iter()
                .all(|a| self.collect_non_static_params(a, out, allow_proj)),
            Kind::FnPtr(params, ret) => {
                let ps = self.cx.types.substs(params).to_vec();
                ps.into_iter()
                    .all(|p| self.collect_non_static_params(p, out, allow_proj))
                    && self.collect_non_static_params(ret, out, allow_proj)
            }
            _ => allow_proj,
        }
    }

    pub(in super::super) fn src_non_static_params_shared_with(
        &mut self,
        local: u32,
        peel: bool,
        target: ShareTarget,
    ) -> bool {
        let target_ty = match target {
            ShareTarget::Local(_, ty) | ShareTarget::Ret(ty) => ty,
        };
        let mut src_ty = self.local_ty(local);
        if src_ty == Ty::NONE {
            return false;
        }
        if peel {
            let Kind::Ref(_, inner) = *self.cx.types.kind(src_ty) else {
                return false;
            };
            src_ty = inner;
        }
        let mut src_params = Vec::new();
        let mut dst_params = Vec::new();
        if !self.collect_non_static_params(src_ty, &mut src_params, false)
            || !self.collect_non_static_params(target_ty, &mut dst_params, true)
        {
            return false;
        }
        if !src_params.is_empty() {
            return src_params.iter().all(|p| dst_params.contains(p));
        }
        if self.cx.types.has_params(src_ty) {
            return false;
        }
        self.ast_unbounded_ty_params_shared_with(local, peel, target)
    }

    pub(in super::super) fn callee_param_callable_ret_satisfies_fn_ret(
        &mut self,
        callee: ExprId,
    ) -> bool {
        if self.ret_named_lts.is_empty() {
            return false;
        }
        let mut ty = self.expr_ty(callee);
        while ty != Ty::NONE
            && let Kind::Ref(_, inner) = *self.cx.types.kind(ty)
        {
            ty = inner;
        }
        let Ok(sig) = self.cx.signature(self.item) else {
            return false;
        };
        let param_name = match *self.cx.types.kind(ty) {
            Kind::Param(param_idx) => {
                let Some(name) = self.type_param_name_by_index(&sig, param_idx) else {
                    return false;
                };
                Some(name)
            }
            Kind::Closure(..) if self.closure_expr_of(callee).is_none() => None,
            _ => return false,
        };
        let mut out_named: Vec<String> = Vec::new();
        let mut found_output = false;
        let mut bad = false;
        let mut inspect_bounds =
            |body: &Body,
             src: &Source,
             generics: &[crate::body::sig::Generic],
             preds: &[crate::body::sig::Predicate]| {
                let mut check_bound = |b: &Bound| {
                    let Bound::Trait { path, .. } = b else { return };
                    let segs = body.list(body.path(*path).segments);
                    let Some(&last) = segs.last() else { return };
                    let Some(Args::Paren {
                        output: Some(out_ty),
                        ..
                    }) = body.segments[last as usize].args
                    else {
                        return;
                    };
                    let mut lts = Lifetimes::default();
                    collect_ty_lifetimes(body, src, out_ty, &mut lts);
                    found_output = true;
                    if lts.has_elided || lts.named.is_empty() {
                        bad = true;
                    } else {
                        for n in lts.named {
                            if !out_named.iter().any(|x| x == n) {
                                out_named.push(n.to_owned());
                            }
                        }
                    }
                };
                for g in generics {
                    if g.kind == GenericKind::Type
                        && param_name.as_deref().is_none_or(|p| src.text(g.name) == p)
                    {
                        for &bid in body.list(g.bounds) {
                            check_bound(&body.bounds[bid as usize]);
                        }
                    }
                }
                for pred in preds {
                    if param_name
                        .as_deref()
                        .is_none_or(|p| pred_matches_name_in(body, src, pred, p))
                    {
                        for &bid in body.list(pred.bounds) {
                            check_bound(&body.bounds[bid as usize]);
                        }
                    }
                }
            };
        inspect_bounds(&sig.body, self.src, &sig.generics, &sig.predicates);
        if let Some(block) = self.cx.owner_impl(self.item)
            && let Ok(hdr) = self.cx.impl_header(block)
        {
            let impl_src = &self.cx.impl_file(block).source;
            inspect_bounds(&hdr.body, impl_src, &hdr.generics, &hdr.predicates);
        }
        if !found_output || bad || out_named.is_empty() {
            return false;
        }
        let req = self.ret_named_lts.clone();
        out_named.iter().all(|lt| {
            req.iter()
                .all(|r| lifetime_outlives_in_item(self.cx, self.item, &sig, self.src, lt, r))
        })
    }

    fn type_param_name_by_index(&mut self, sig: &Signature, target: u16) -> Option<String> {
        let mut idx = 0u16;
        if let Some(impl_ref) = self.cx.owner_impl(self.item) {
            if let Ok(header) = self.cx.impl_header(impl_ref) {
                let impl_src = &self.cx.impl_file(impl_ref).source;
                for g in crate::sema::infer::scope::type_params(&header.generics) {
                    if idx == target {
                        return Some(impl_src.text(g.name).to_owned());
                    }
                    idx += 1;
                }
            }
        } else if let Some(trait_ref) = self.cx.owner_trait(self.item) {
            if idx == target {
                return Some("Self".to_owned());
            }
            idx += 1;
            if let Ok(tg) = self.cx.trait_generics(trait_ref) {
                let tsrc = &self.cx.file(trait_ref).source;
                for g in crate::sema::infer::scope::type_params(&tg.1.params) {
                    if idx == target {
                        return Some(tsrc.text(g.name).to_owned());
                    }
                    idx += 1;
                }
            }
        }
        for g in crate::sema::infer::scope::type_params(&sig.generics) {
            if idx == target {
                return Some(self.src.text(g.name).to_owned());
            }
            idx += 1;
        }
        None
    }

    fn collect_non_static_ty_param_names(&mut self, sig: &Signature) -> Vec<String> {
        let src = self.src;
        let mut out = Vec::new();
        let mut idx = 0u16;
        if let Some(impl_ref) = self.cx.owner_impl(self.item) {
            if let Ok(header) = self.cx.impl_header(impl_ref) {
                let impl_src = &self.cx.impl_file(impl_ref).source;
                for g in crate::sema::infer::scope::type_params(&header.generics) {
                    if !self.static_type_params.contains(&idx) {
                        out.push(impl_src.text(g.name).to_owned());
                    }
                    idx += 1;
                }
            }
        } else if let Some(trait_ref) = self.cx.owner_trait(self.item) {
            if !self.static_type_params.contains(&idx) {
                out.push("Self".to_owned());
            }
            idx += 1;
            if let Ok(tg) = self.cx.trait_generics(trait_ref) {
                let tsrc = &self.cx.file(trait_ref).source;
                for g in crate::sema::infer::scope::type_params(&tg.1.params) {
                    if !self.static_type_params.contains(&idx) {
                        out.push(tsrc.text(g.name).to_owned());
                    }
                    idx += 1;
                }
            }
        }
        for g in crate::sema::infer::scope::type_params(&sig.generics) {
            if !self.static_type_params.contains(&idx) {
                out.push(src.text(g.name).to_owned());
            }
            idx += 1;
        }
        out
    }

    fn param_ast_ty(&self, sig: &Signature, local: u32, peel: bool) -> Option<ParamAst> {
        let mut cursor = 0usize;
        if let Some((kind, _)) = sig.receiver {
            if self.typed.params.first() == Some(&local) {
                return match kind {
                    SelfKind::Typed(ty) => Self::peel_sig_ast_ty(sig, ty, peel),
                    SelfKind::Ref | SelfKind::RefMut if peel => Some(ParamAst::SelfTy),
                    SelfKind::Value if !peel => Some(ParamAst::SelfTy),
                    _ => None,
                };
            }
            cursor = 1;
        }
        for (idx, &(_, param_ty)) in sig.params.iter().enumerate() {
            if self.typed.params.get(cursor + idx) == Some(&local) {
                return Self::peel_sig_ast_ty(sig, param_ty, peel);
            }
        }
        None
    }

    fn peel_sig_ast_ty(sig: &Signature, ty: TyId, peel: bool) -> Option<ParamAst> {
        if !peel {
            return Some(ParamAst::Sig(ty));
        }
        match *sig.body.ty(ty) {
            AstTy::Ref { ty: inner, .. } => Some(ParamAst::Sig(inner)),
            _ => None,
        }
    }

    fn param_ast_unbounded(
        &mut self,
        sig: &Signature,
        ast: ParamAst,
        non_static: &[String],
    ) -> Vec<String> {
        let mut out = Vec::new();
        match ast {
            ParamAst::Sig(ty_id) => {
                let src = self.src;
                collect_ast_unbounded_params(
                    self.cx, self.item, &sig.body, src, ty_id, non_static, &mut out,
                );
            }
            ParamAst::SelfTy => {
                if let Some(impl_ref) = self.cx.owner_impl(self.item)
                    && let Ok(hdr) = self.cx.impl_header(impl_ref)
                {
                    let impl_src = &self.cx.impl_file(impl_ref).source;
                    push_matching_params(&hdr.body, impl_src, hdr.self_ty, non_static, &mut out);
                } else if non_static.iter().any(|s| s == "Self") {
                    out.push("Self".to_owned());
                }
            }
        }
        out
    }

    fn ast_unbounded_ty_params_shared_with(
        &mut self,
        local: u32,
        peel: bool,
        target: ShareTarget,
    ) -> bool {
        let Ok(sig) = self.cx.signature(self.item) else {
            return false;
        };
        let non_static = self.collect_non_static_ty_param_names(&sig);
        let Some(src_ast) = self.param_ast_ty(&sig, local, peel) else {
            return false;
        };
        let src_names = self.param_ast_unbounded(&sig, src_ast, &non_static);
        if src_names.is_empty() {
            return false;
        }
        let dst_names = match target {
            ShareTarget::Ret(_) => {
                let Some(ret_ast) = sig.ret else {
                    return false;
                };
                self.param_ast_unbounded(&sig, ParamAst::Sig(ret_ast), &non_static)
            }
            ShareTarget::Local(dst_local, _) => {
                if let Some(dst_ast) = self.param_ast_ty(&sig, dst_local, false) {
                    self.param_ast_unbounded(&sig, dst_ast, &non_static)
                } else if let Some(&ann_ty) = self.variance.local_ann_ast_ty.get(&dst_local) {
                    let (body, src) = (self.body, self.src);
                    let mut out = Vec::new();
                    collect_ast_unbounded_params(
                        self.cx,
                        self.item,
                        body,
                        src,
                        ann_ty,
                        &non_static,
                        &mut out,
                    );
                    out
                } else {
                    return false;
                }
            }
        };
        src_names.iter().all(|n| dst_names.contains(n))
    }
}

fn push_matching_params(
    body: &Body,
    src: &Source,
    ty_id: TyId,
    non_static: &[String],
    out: &mut Vec<String>,
) {
    let mut lts = Lifetimes::default();
    collect_ty_lifetimes(body, src, ty_id, &mut lts);
    for &name in &lts.names {
        if non_static.iter().any(|s| s == name) && !out.iter().any(|s| s == name) {
            out.push(name.to_owned());
        }
    }
}

fn collect_ast_unbounded_params(
    cx: &mut crate::sema::Context<'_>,
    item: crate::names::ItemRef,
    body: &Body,
    src: &Source,
    ty_id: TyId,
    non_static: &[String],
    out: &mut Vec<String>,
) {
    let mut lts = Lifetimes::default();
    collect_ty_lifetimes(body, src, ty_id, &mut lts);
    for &name in &lts.names {
        if name == "Self"
            && let Some(impl_ref) = cx.owner_impl(item)
            && let Ok(hdr) = cx.impl_header(impl_ref)
        {
            let impl_src = &cx.impl_file(impl_ref).source;
            push_matching_params(&hdr.body, impl_src, hdr.self_ty, non_static, out);
        }
        if non_static.iter().any(|s| s == name) && !out.iter().any(|s| s == name) {
            out.push(name.to_owned());
        }
    }
}

pub(in super::super) fn for_each_param_bound_list(
    sig: &Signature,
    src: &Source,
    param_ty: TyId,
    mut visit: impl FnMut(crate::body::List),
) {
    match *sig.body.ty(param_ty) {
        AstTy::ImplTrait(_, bounds) | AstTy::DynTrait(bounds) => visit(bounds),
        AstTy::Ref { ty: inner, .. } => {
            if let AstTy::ImplTrait(_, bounds) | AstTy::DynTrait(bounds) = *sig.body.ty(inner) {
                visit(bounds);
            }
        }
        AstTy::Path(path) => {
            let p = sig.body.path(path);
            let segs = sig.body.list(p.segments);
            if p.qself.is_none() && segs.len() == 1 {
                let name = src.text(sig.body.segments[segs[0] as usize].name);
                for g in sig
                    .generics
                    .iter()
                    .filter(|g| g.kind == GenericKind::Type && src.text(g.name) == name)
                {
                    visit(g.bounds);
                }
                for pred in sig
                    .predicates
                    .iter()
                    .filter(|pred| pred_matches_name(sig, src, pred, name))
                {
                    visit(pred.bounds);
                }
            }
        }
        _ => {}
    }
}

pub(in super::super) fn callable_param_inputs(
    sig: &Signature,
    src: &Source,
    param_ty: TyId,
) -> Vec<TyId> {
    let mut inputs_out = Vec::new();
    for_each_param_bound_list(sig, src, param_ty, |list| {
        for &b_id in sig.body.list(list) {
            if let Bound::Trait { path, .. } = sig.body.bounds[b_id as usize]
                && let Some(&seg_id) = sig.body.list(sig.body.path(path).segments).last()
                && let seg = sig.body.segments[seg_id as usize]
                && matches!(src.text(seg.name), "Fn" | "FnMut" | "FnOnce")
                && let Some(Args::Paren { inputs, .. }) = seg.args
            {
                inputs_out.extend(sig.body.list(inputs).iter().copied().map(TyId));
            }
        }
    });
    inputs_out
}

pub(in super::super) fn collect_implied_static_type_params(
    cx: &mut crate::sema::Context<'_>,
    item: ItemRef,
    sig: &Signature,
    src: &crate::outline::source::Source,
    all_params: &[(u16, String)],
    out: &mut Vec<u16>,
    sig_names: &mut Vec<String>,
) {
    if all_params.is_empty() {
        return;
    }
    let mut implied = FxHashSet::default();
    let mut roots: Vec<TyId> = sig.params.iter().map(|&(_, ty)| ty).collect();
    if let Some((crate::body::sig::SelfKind::Typed(ty), _)) = sig.receiver {
        roots.push(ty);
    }
    for root in roots {
        walk_implied_static_ty(cx, item, &sig.body, src, root, &mut implied);
    }
    for (idx, name) in all_params {
        if implied.contains(name.as_str()) && !out.contains(idx) {
            out.push(*idx);
            sig_names.push(name.clone());
        }
    }
}

fn walk_implied_static_ty(
    cx: &mut crate::sema::Context<'_>,
    item: ItemRef,
    body: &crate::body::Body,
    src: &crate::outline::source::Source,
    ty: TyId,
    implied: &mut FxHashSet<String>,
) {
    match *body.ty(ty) {
        AstTy::Ref { ty: inner, .. }
        | AstTy::Ptr { ty: inner, .. }
        | AstTy::Slice(inner)
        | AstTy::Array(inner, _)
        | AstTy::Paren(inner) => {
            walk_implied_static_ty(cx, item, body, src, inner, implied);
        }
        AstTy::Tuple(list) => {
            for &id in body.list(list) {
                walk_implied_static_ty(cx, item, body, src, TyId(id), implied);
            }
        }
        AstTy::Path(pid) => {
            let path = body.path(pid);
            let segs = body.list(path.segments);
            if let Some(&last_id) = segs.last() {
                let seg = body.segments[last_id as usize];
                if let Some(Args::Angle(args)) = seg.args {
                    let non_lt_args: Vec<crate::body::GenericArg> = body
                        .list(args)
                        .iter()
                        .map(|&a| body.args[a as usize])
                        .filter(|a| {
                            matches!(
                                a,
                                crate::body::GenericArg::Ty(_) | crate::body::GenericArg::Const(_)
                            )
                        })
                        .collect();
                    if !non_lt_args.is_empty()
                        && let Some(adt_item) = super::super::checks::resolve_ast_type_path(
                            cx,
                            Some(item),
                            body,
                            src,
                            pid,
                        )
                        && let Ok(def) = cx.adt_def(adt_item)
                    {
                        let adt_src = &cx.file(adt_item).source;
                        let non_lt_params = def
                            .generics
                            .params
                            .iter()
                            .filter(|g| g.kind != GenericKind::Lifetime);
                        for (g, arg) in non_lt_params.zip(&non_lt_args) {
                            let (GenericKind::Type, crate::body::GenericArg::Ty(arg_ty)) =
                                (g.kind, *arg)
                            else {
                                continue;
                            };
                            let has_static = def.body.list(g.bounds).iter().any(|&b| {
                                matches!(
                                    def.body.bounds[b as usize],
                                    crate::body::Bound::Lifetime(lt) if adt_src.text(lt) == "'static"
                                )
                            });
                            if has_static && let AstTy::Path(ap) = *body.ty(arg_ty) {
                                let asegs = body.list(body.path(ap).segments);
                                if body.path(ap).qself.is_none() && asegs.len() == 1 {
                                    implied.insert(
                                        src.text(body.segments[asegs[0] as usize].name).to_owned(),
                                    );
                                }
                            }
                        }
                    }
                    for arg in non_lt_args {
                        if let crate::body::GenericArg::Ty(arg_ty) = arg {
                            walk_implied_static_ty(cx, item, body, src, arg_ty, implied);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

impl Checker<'_, '_> {
    fn check_tuple_elem_lts(
        &mut self,
        sig: &crate::body::sig::Signature,
        site: ExprId,
        ty: TyId,
        sources: &[BorrowSource],
    ) -> Result<()> {
        let mut elem_lts = Lifetimes::default();
        collect_ty_lifetimes(&sig.body, self.src, ty, &mut elem_lts);
        if elem_lts.named.is_empty() {
            return Ok(());
        }
        for src in sources {
            self.check_return_named_lt_against(site, src, &elem_lts.named, None)?;
        }
        Ok(())
    }

    fn check_tuple_sources_lts(
        &mut self,
        sig: &crate::body::sig::Signature,
        site: ExprId,
        ty: TyId,
        ts: &super::super::propagate::TupleSources,
    ) -> Result<()> {
        match (sig.body.ty(ty), ts) {
            (AstTy::Tuple(ret_elems), super::super::propagate::TupleSources::Tuple(elems)) => {
                let ret_ids: Vec<TyId> = sig
                    .body
                    .list(*ret_elems)
                    .iter()
                    .copied()
                    .map(TyId)
                    .collect();
                if elems.len() == ret_ids.len() {
                    for (elem_ts, &t_id) in elems.iter().zip(&ret_ids) {
                        self.check_tuple_sources_lts(sig, site, t_id, elem_ts)?;
                    }
                }
                Ok(())
            }
            (_, super::super::propagate::TupleSources::Leaf { sources, .. }) => {
                self.check_tuple_elem_lts(sig, site, ty, sources)
            }
            _ => Ok(()),
        }
    }

    pub(in super::super) fn check_return_tuple_named_lt(
        &mut self,
        expr: ExprId,
        state: &super::super::State,
    ) -> Result<()> {
        if self.closure_depth != 0 || self.ret_named_lts.is_empty() {
            return Ok(());
        }
        let Ok(sig) = self.cx.signature(self.item) else {
            return Ok(());
        };
        let Some(ret_ast) = sig.ret else {
            return Ok(());
        };
        let AstTy::Tuple(ret_elems) = *sig.body.ty(ret_ast) else {
            return Ok(());
        };
        let expr = self.return_diag_site(expr);
        if let Expr::If(_, then, otherwise) = *self.body.expr(expr) {
            self.check_return_tuple_named_lt(then, state)?;
            if let Some(alt) = otherwise {
                self.check_return_tuple_named_lt(alt, state)?;
            }
            return Ok(());
        }
        if let Expr::Match(_, arms) = *self.body.expr(expr) {
            for id in self.body.list(arms).to_vec() {
                self.check_return_tuple_named_lt(self.body.arms[id as usize].body, state)?;
            }
            return Ok(());
        }
        let ret_ids: Vec<TyId> = sig.body.list(ret_elems).iter().copied().map(TyId).collect();
        if let Expr::Tuple(expr_elems) = *self.body.expr(expr) {
            let expr_ids = self.body.list(expr_elems).to_vec();
            if expr_ids.len() == ret_ids.len() {
                for (&e_id, &t_id) in expr_ids.iter().zip(&ret_ids) {
                    let elem_expr = ExprId(e_id);
                    let sources = self.expr_borrow_sources(elem_expr, state);
                    self.check_tuple_elem_lts(&sig, elem_expr, t_id, &sources)?;
                }
            }
            return Ok(());
        }
        if let Some(local) = self.expr_plain_local(expr)
            && let Some(ts) = state.tuple_elem_sources.get(&local).cloned()
        {
            self.check_tuple_sources_lts(&sig, expr, ret_ast, &ts)?;
        }
        Ok(())
    }
}
