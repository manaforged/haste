use anyhow::Result;

use crate::body::Body;
use crate::body::PathId;
use crate::body::sig::ImplHeader;
use crate::diag::DiagnosticKind;
use crate::names::ItemRef;
use crate::outline::item::ItemKind;

use super::super::super::Context;
use super::super::super::impls::{ImplRef, head as type_head};
use super::super::super::ty::{Kind, Ty};
use super::super::Infer;
use super::super::scope::type_params;
use super::compat::{fresh_impl_header, impl_block_span, impl_diag, run_impl_diag, unify_headers};

fn classify_orphan_ty(cx: &Context<'_>, krate: u32, mut ty: Ty) -> Option<bool> {
    loop {
        match *cx.types.kind(ty) {
            Kind::Ref(_, inner) => ty = inner,
            Kind::Adt(adt, substs)
                if cx.lang(adt) == Some("owned_box") || cx.has_attr(adt, "fundamental") =>
            {
                ty = *cx.types.substs(substs).first()?;
            }
            Kind::Adt(item, _) | Kind::Dyn(item, ..) => {
                return (item.krate == krate).then_some(true);
            }
            Kind::Param(_) => return Some(false),
            _ => return None,
        }
    }
}

fn orphan_allows(
    infer: &mut Infer<'_, '_>,
    block: ImplRef,
    outer: usize,
    header: &ImplHeader,
    krate: u32,
) -> bool {
    let args: Vec<Ty> = (0..outer)
        .map(|i| infer.cx.types.intern(Kind::Param(i as u16)))
        .collect();
    let Ok(frame) = infer.impl_frame_of(block, &args, None) else {
        return true;
    };
    let Ok(self_ty) = infer.with_frame(frame, |i| i.lower_ty(&header.body, header.self_ty)) else {
        return true;
    };
    let Ok(trait_args) = infer.impl_trait_args(block, &args, self_ty) else {
        return true;
    };
    std::iter::once(&self_ty)
        .chain(&trait_args)
        .find_map(|&ty| classify_orphan_ty(infer.cx, krate, ty))
        .unwrap_or(false)
}

fn inherent_member_keys(cx: &Context<'_>, block: ImplRef) -> Vec<(bool, String)> {
    cx.members(block)
        .into_iter()
        .map(|m| {
            (
                cx.item(m).1.kind == ItemKind::Type,
                cx.plain_name(m).to_owned(),
            )
        })
        .collect()
}

pub(super) fn check_inherent_impl_coherence(cx: &mut Context<'_>, block: ImplRef) -> Result<()> {
    let krate = block.krate();
    run_impl_diag(cx, block, |infer| {
        let Ok((block_args, self_ty, _)) = fresh_impl_header(infer, block, false) else {
            return Ok(None);
        };
        let resolved = infer.resolve(self_ty);
        if !matches!(*infer.cx.types.kind(resolved), Kind::Adt(item, _) | Kind::Dyn(item, ..) if item.krate == krate)
        {
            return Ok(Some(impl_diag(
                DiagnosticKind::Type,
                "cannot define inherent `impl` for a type outside of the crate where the type is defined",
                impl_block_span(infer.cx, block),
                "impl for type defined outside of crate",
                None,
            )));
        }
        let Some(head_key) = type_head(infer.cx.types.kind(resolved)) else {
            return Ok(None);
        };
        let members = inherent_member_keys(infer.cx, block);
        if let Some((_, name)) = members
            .iter()
            .enumerate()
            .find_map(|(i, k)| members[..i].contains(k).then_some(k))
        {
            return Ok(Some(impl_diag(
                DiagnosticKind::Type,
                format!("duplicate definitions with name `{name}`"),
                impl_block_span(infer.cx, block),
                format!("duplicate definitions for `{name}`"),
                None,
            )));
        }
        for other in infer.cx.inherent(head_key) {
            if other == block || other.krate() != krate {
                continue;
            }
            let Some((_, dup)) = inherent_member_keys(infer.cx, other)
                .into_iter()
                .find(|k| members.contains(k))
            else {
                continue;
            };
            if inherent_impls_overlap(infer, (block, &block_args, self_ty), other, krate)? {
                return Ok(Some(impl_diag(
                    DiagnosticKind::Type,
                    format!("duplicate definitions with name `{dup}`"),
                    impl_block_span(infer.cx, block),
                    format!("duplicate definitions for `{dup}`"),
                    Some((impl_block_span(infer.cx, other), "other definition here")),
                )));
            }
        }
        Ok(None)
    })
}

fn inherent_impls_overlap(
    infer: &mut Infer<'_, '_>,
    (block, block_args, self_ty): (ImplRef, &[Ty], Ty),
    other: ImplRef,
    krate: u32,
) -> Result<bool> {
    infer.probe(|infer| {
        let Ok((other_args, other_ty, _)) = fresh_impl_header(infer, other, false) else {
            return Ok(false);
        };
        Ok(infer.unifies(self_ty, other_ty)
            && !impl_bounds_disjoint(infer, block, block_args, self_ty, krate)?
            && !impl_bounds_disjoint(infer, other, &other_args, other_ty, krate)?)
    })
}

pub(super) fn check_trait_impl_rules(
    cx: &mut Context<'_>,
    block: ImplRef,
    of: ItemRef,
    header: &ImplHeader,
    negative: bool,
) -> Result<()> {
    let (krate, outer) = (block.krate(), type_params(&header.generics).count());
    run_impl_diag(cx, block, |infer| {
        if of.krate != krate && !orphan_allows(infer, block, outer, header, krate) {
            return Ok(Some(impl_diag(
                DiagnosticKind::Trait,
                "only traits defined in the current crate can be implemented for arbitrary types",
                impl_block_span(infer.cx, block),
                "impl doesn't use only types from inside the current crate",
                None,
            )));
        }
        if negative {
            return Ok(None);
        }
        let Ok((_, self_ty, trait_args)) = fresh_impl_header(infer, block, true) else {
            return Ok(None);
        };
        let head_key = type_head(infer.cx.types.kind(infer.resolve(self_ty)));
        let mut holders = infer.holders(of, self_ty, &trait_args);
        if !holders.contains(&krate) {
            holders.push(krate);
        }
        for other in infer.cx.trait_impls(of, head_key, &holders) {
            if other != block && trait_impls_overlap(infer, block, other, krate)? {
                return Ok(Some(impl_diag(
                    DiagnosticKind::Trait,
                    format!(
                        "conflicting implementations of trait `{}`",
                        infer.cx.name(of)
                    ),
                    impl_block_span(infer.cx, block),
                    "conflicting implementation",
                    Some((
                        impl_block_span(infer.cx, other),
                        "first implementation here",
                    )),
                )));
            }
        }
        Ok(None)
    })
}

fn trait_impls_overlap(
    infer: &mut Infer<'_, '_>,
    block: ImplRef,
    other: ImplRef,
    krate: u32,
) -> Result<bool> {
    infer.probe(|infer| {
        let Some((pa, sa, pb, sb)) = unify_headers(infer, block, other, true) else {
            return Ok(false);
        };
        if impl_bounds_disjoint(infer, block, &pa, sa, krate)?
            || impl_bounds_disjoint(infer, other, &pb, sb, krate)?
        {
            return Ok(false);
        }
        let (spec_a, spec_b) = (infer.cx.specializable(block), infer.cx.specializable(other));
        let spec = (spec_b
            && !spec_a
            && impl_specializes(infer, block, other)
            && !impl_specializes(infer, other, block))
            || (spec_a
                && !spec_b
                && impl_specializes(infer, other, block)
                && !impl_specializes(infer, block, other));
        Ok(!spec)
    })
}

fn impl_bounds_disjoint(
    infer: &mut Infer<'_, '_>,
    block: ImplRef,
    impl_args: &[Ty],
    self_ty: Ty,
    krate: u32,
) -> Result<bool> {
    let header = infer.cx.impl_header(block)?;
    let frame = infer.impl_frame_of(block, impl_args, Some(self_ty))?;
    let home = frame.home;
    infer.with_frame(frame, |infer| {
        let mut checks: Vec<(Ty, u32)> = type_params(&header.generics)
            .zip(impl_args)
            .flat_map(|(g, &ty)| header.body.list(g.bounds).iter().map(move |&b| (ty, b)))
            .collect();
        for pred in &header.predicates {
            if let Some(ty_id) = pred.ty
                && let Ok(ty) = infer.lower_ty(&header.body, ty_id)
            {
                checks.extend(header.body.list(pred.bounds).iter().map(|&b| (ty, b)));
            }
        }
        for (ty, bound) in checks {
            let Some((tr, path)) = infer.bound_trait_at(&header.body, bound, home) else {
                continue;
            };
            if bound_never_holds(infer, (tr, path, &header.body), infer.resolve(ty), krate)? {
                return Ok(true);
            }
        }
        Ok(false)
    })
}

/// Whether `ty: tr` can never hold, by RFC 1023 negative reasoning over traits and types this crate owns.
fn bound_never_holds(
    infer: &mut Infer<'_, '_>,
    (tr, path, body): (ItemRef, PathId, &Body),
    ty: Ty,
    krate: u32,
) -> Result<bool> {
    let (open, callable_ty, head) = {
        let kind = infer.cx.types.kind(ty);
        (
            matches!(kind, Kind::Var(_) | Kind::IntVar(_) | Kind::FloatVar(_)),
            matches!(
                kind,
                Kind::Closure(..) | Kind::FnDef(..) | Kind::FnPtr(..) | Kind::Dyn(..)
            ),
            type_head(kind),
        )
    };
    if open {
        return Ok(false);
    }
    if (infer.is_callable_trait(tr) && !callable_ty)
        || (infer.cx.lang(tr) == Some("fn_ptr_trait") && !infer.compiler_impl(tr, ty))
        || head.is_some_and(|h| infer.cx.negative_impl(tr, h, &[krate, tr.krate]))
    {
        return Ok(true);
    }
    if infer.cx.types.has_projs(infer.resolve(ty)) {
        return Ok(false);
    }
    let Ok(args) = infer.bound_args(tr, body, path, ty) else {
        return Ok(false);
    };
    if args
        .iter()
        .any(|&a| infer.cx.types.has_projs(infer.resolve(a)))
    {
        return Ok(false);
    }
    let knowable = tr.krate == krate
        || std::iter::once(ty)
            .chain(args.iter().copied())
            .find_map(|t| classify_orphan_ty(infer.cx, krate, infer.resolve(t)))
            == Some(true);
    Ok(knowable
        && infer.probe(|i| {
            let cycles = i.cycle_hits;
            let none = i
                .applicable(tr, ty, &args, 0)
                .is_ok_and(|found| found.is_empty());
            none && i.cycle_hits == cycles && !i.compiler_impl(tr, ty)
        }))
}

fn impl_specializes(infer: &mut Infer<'_, '_>, special: ImplRef, general: ImplRef) -> bool {
    infer.probe(|infer| {
        let Some((params, _, _, _)) = unify_headers(infer, special, general, true) else {
            return false;
        };
        let roots: Vec<Ty> = params.iter().map(|&p| infer.resolve(p)).collect();
        roots.iter().enumerate().all(|(i, r)| {
            matches!(infer.cx.types.kind(*r), Kind::Var(_)) && !roots[..i].contains(r)
        })
    })
}

#[cfg(test)]
#[path = "coherence_tests.rs"]
mod tests;
