use anyhow::Result;

use crate::body::sig::{GenericKind, Signature};
use crate::body::{Bound, Expr, ExprId, List, Ty as AstTy, TyId};
use crate::names::ItemRef;
use crate::outline::source::Source;

use super::super::calls::Lifetimes;
use super::super::calls::lifetimes::collect_ty_lifetimes;
use super::super::{Checker, State};

impl Checker<'_, '_> {
    pub(super) fn check_rpit_auto_trait_args(
        &mut self,
        sig: &Signature,
        fn_item: Option<ItemRef>,
        has_self_arg: bool,
        arg_ids: &[u32],
        state: &State,
    ) -> Result<()> {
        let sig_src = fn_item.map_or(self.src, |item| self.cx.item(item).0);
        let param_args = if has_self_arg {
            arg_ids.get(1..).unwrap_or(&[])
        } else {
            arg_ids
        };
        for (idx, &arg_id) in param_args.iter().enumerate() {
            let Some(&(_, param_ty)) = sig.params.get(idx) else {
                continue;
            };
            if !param_requires_auto_trait(sig, sig_src, param_ty) {
                continue;
            }
            self.check_rpit_call_arg(ExprId(arg_id), state)?;
        }
        Ok(())
    }

    fn check_rpit_call_arg(&mut self, arg: ExprId, state: &State) -> Result<()> {
        let unwrapped = self.unwrap_parens(arg);
        let Expr::Call(callee, inner_args) = *self.body.expr(unwrapped) else {
            return Ok(());
        };
        let Some(inner_item) = self.callee_fn_item(unwrapped, callee) else {
            return Ok(());
        };
        if self.crate_is_edition_2024(inner_item.krate) {
            return Ok(());
        }
        let Ok(inner_sig) = self.cx.signature(inner_item) else {
            return Ok(());
        };
        let inner_src = self.cx.item(inner_item).0;
        let Some(uncaptured) = uncaptured_rpit_lifetimes(&inner_sig, inner_src) else {
            return Ok(());
        };
        let constrained_params = type_params_using_lifetimes(&inner_sig, inner_src, &uncaptured);
        if constrained_params.is_empty() {
            return Ok(());
        }
        let args: Vec<u32> = self.body.list(inner_args).to_vec();
        for (idx, &inner_arg_id) in args.iter().enumerate() {
            let Some(&(_, param_ty)) = inner_sig.params.get(idx) else {
                continue;
            };
            let Some(name) = single_path_name(&inner_sig.body, inner_src, param_ty) else {
                continue;
            };
            if !constrained_params.contains(&name) {
                continue;
            }
            let inner_arg = ExprId(inner_arg_id);
            let sources = self.expr_borrow_sources(inner_arg, state);
            if !sources.is_empty() {
                self.check_caller_lt_sources(arg, &sources, true, &[], false)?;
            }
        }
        Ok(())
    }

    fn callee_fn_item(&self, call_expr: ExprId, callee: ExprId) -> Option<ItemRef> {
        let res = self
            .typed
            .res
            .get(&callee)
            .or_else(|| self.typed.res.get(&call_expr))?;
        match *res {
            crate::sema::infer::Res::Fn(item, _) => Some(item),
            _ => None,
        }
    }

    fn crate_is_edition_2024(&self, krate: u32) -> bool {
        self.cx
            .names
            .crates
            .get(krate as usize)
            .is_some_and(|c| c.edition == "2024")
    }
}

fn single_path_name<'s>(body: &crate::body::Body, src: &'s Source, ty: TyId) -> Option<&'s str> {
    let AstTy::Path(path_id) = *body.ty(ty) else {
        return None;
    };
    let path = body.path(path_id);
    let segs = body.list(path.segments);
    if path.qself.is_some() || segs.len() != 1 {
        return None;
    }
    Some(src.text(body.segments[segs[0] as usize].name))
}

fn bounds_have_auto_trait(body: &crate::body::Body, src: &Source, bounds: List) -> bool {
    body.list(bounds).iter().any(|&b_id| {
        let Bound::Trait { path, .. } = body.bounds[b_id as usize] else {
            return false;
        };
        let segs = body.list(body.path(path).segments);
        segs.last()
            .is_some_and(|&s| matches!(src.text(body.segments[s as usize].name), "Send" | "Sync"))
    })
}

fn param_requires_auto_trait(sig: &Signature, src: &Source, param_ty: TyId) -> bool {
    if let AstTy::ImplTrait(_, bounds) = *sig.body.ty(param_ty) {
        return bounds_have_auto_trait(&sig.body, src, bounds);
    }
    let Some(name) = single_path_name(&sig.body, src, param_ty) else {
        return false;
    };
    let on_generic = sig.generics.iter().any(|g| {
        matches!(g.kind, GenericKind::Type)
            && src.text(g.name) == name
            && bounds_have_auto_trait(&sig.body, src, g.bounds)
    });
    if on_generic {
        return true;
    }
    sig.predicates.iter().any(|p| {
        p.ty.is_some_and(|t| single_path_name(&sig.body, src, t) == Some(name))
            && bounds_have_auto_trait(&sig.body, src, p.bounds)
    })
}

fn uncaptured_rpit_lifetimes<'s>(sig: &Signature, src: &'s Source) -> Option<Vec<&'s str>> {
    if sig.is_async {
        return None;
    }
    let ret = sig.ret?;
    let AstTy::ImplTrait(_, bounds) = *sig.body.ty(ret) else {
        return None;
    };
    let mut ret_lts = Lifetimes::default();
    collect_ty_lifetimes(&sig.body, src, ret, &mut ret_lts);
    if sig
        .body
        .list(bounds)
        .iter()
        .any(|&b_id| matches!(sig.body.bounds[b_id as usize], Bound::Use(_)))
    {
        return None;
    }
    let uncaptured: Vec<&'s str> = sig
        .generics
        .iter()
        .filter(|g| matches!(g.kind, GenericKind::Lifetime))
        .map(|g| src.text(g.name))
        .filter(|name| !ret_lts.named.contains(name))
        .collect();
    (!uncaptured.is_empty()).then_some(uncaptured)
}

fn type_params_using_lifetimes<'s>(
    sig: &Signature,
    src: &'s Source,
    lts: &[&'s str],
) -> Vec<&'s str> {
    let mut out = Vec::new();
    let bounds_use_lt = |bounds: List| {
        sig.body.list(bounds).iter().any(|&b_id| {
            let Bound::Trait { path, .. } = sig.body.bounds[b_id as usize] else {
                return false;
            };
            let mut found = Lifetimes::default();
            for &seg_id in sig.body.list(sig.body.path(path).segments) {
                if let Some(crate::body::Args::Angle(list)) =
                    sig.body.segments[seg_id as usize].args
                {
                    for &arg_id in sig.body.list(list) {
                        if let crate::body::GenericArg::Lifetime(lt) =
                            sig.body.args[arg_id as usize]
                        {
                            found.named.push(src.text(lt));
                        }
                    }
                }
            }
            found.named.iter().any(|n| lts.contains(n))
        })
    };
    for g in &sig.generics {
        if matches!(g.kind, GenericKind::Type) && bounds_use_lt(g.bounds) {
            let name = src.text(g.name);
            if !out.contains(&name) {
                out.push(name);
            }
        }
    }
    for p in &sig.predicates {
        if let Some(ty) = p.ty
            && let Some(name) = single_path_name(&sig.body, src, ty)
            && bounds_use_lt(p.bounds)
            && !out.contains(&name)
        {
            out.push(name);
        }
    }
    out
}
