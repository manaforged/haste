use std::sync::Arc;

use anyhow::{Result, bail};

use crate::body::adt::AdtDef;
use crate::body::sig::{Generic, GenericKind, ImplHeader, Predicate, SelfKind, Signature};
use crate::body::{Body, Ty as SyntaxTy, TyId};
use crate::names::{ItemRef, ModRef};
use crate::outline::item::ItemKind;
use crate::outline::source::Source;

use super::super::impls::{ImplRef, head};
use super::super::traits::TraitGenerics;
use super::super::ty::{Kind, Mut, Ty};
use super::{Fields, Infer};

/// Where inference reads names from: the file and module of an item, its type parameters and `Self`.
pub struct Frame<'a> {
    pub src: &'a Source,
    pub home: ModRef,
    pub generics: Vec<(&'a str, Ty)>,
    pub self_ty: Option<Ty>,
    pub block: Option<ImplRef>,
    /// The function or type whose header the frame reads, whose bounds name the traits of its type parameters.
    pub item: Option<ItemRef>,
    /// The function whose body declares the items that the frame's names may refer to.
    pub root: Option<ItemRef>,
}

/// A header whose types are lowered once in generic form: the fields of an ADT, the signature of a function, or the self type of an impl.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Form {
    Adt(ItemRef),
    Fn(ItemRef),
    Impl(ImplRef),
}

impl Form {
    /// The function whose body declares the header, when a body does.
    fn root(self) -> Option<ItemRef> {
        match self {
            Form::Adt(item) | Form::Fn(item) => item.declaring_body(),
            Form::Impl(block) => block.root(),
        }
    }
}

fn instantiate_ty(mut types: &super::super::ty::Types, ty: Ty, args: &[Ty]) -> Ty {
    if !types.has_params(ty) {
        return ty;
    }
    if let Kind::Param(index) = *types.kind(ty) {
        return args.get(index as usize).copied().unwrap_or(ty);
    }
    let Ok(mapped) = super::super::ty::try_map_children::<_, std::convert::Infallible>(
        &mut types,
        ty,
        |t| *t,
        &mut |t, inner| Ok(instantiate_ty(*t, inner, args)),
    );
    mapped
}

/// The names of the type parameters of `params` in `src`, each paired with its argument in `args`.
pub fn named_args<'a>(src: &'a Source, params: &[Generic], args: &[Ty]) -> Vec<(&'a str, Ty)> {
    type_params(params)
        .map(|generic| src.text(generic.name))
        .zip(args.iter().copied())
        .collect()
}

/// The parameters of `params` that take a type argument.
pub fn type_params(params: &[Generic]) -> impl Iterator<Item = &Generic> {
    params
        .iter()
        .filter(|generic| generic.kind != GenericKind::Lifetime)
}

/// A header whose generic parameters and where clauses bound the type parameters of the frame.
pub(super) enum Header {
    Fn(Arc<Signature>),
    Adt(Arc<AdtDef>),
    Impl(Arc<ImplHeader>),
    Generics(Arc<TraitGenerics>),
}

impl Header {
    /// The arena, generic parameters and where predicates of the header.
    pub(super) fn parts(&self) -> (&Body, &[Generic], &[Predicate]) {
        match self {
            Header::Fn(sig) => (&sig.body, &sig.generics, &sig.predicates),
            Header::Adt(def) => (&def.body, &def.generics.params, &def.generics.predicates),
            Header::Impl(header) => (&header.body, &header.generics, &header.predicates),
            Header::Generics(def) => (&def.0, &def.1.params, &def.1.predicates),
        }
    }
}

/// The bounds that a header puts on its type parameter `name`: those on the parameter, then those of the where predicates on it.
pub(in crate::sema) fn named_bounds(
    arena: &Body,
    src: &Source,
    (generics, predicates): (&[Generic], &[Predicate]),
    name: &str,
) -> Vec<u32> {
    let declared = generics
        .iter()
        .filter(|generic| same_param(src.text(generic.name), name))
        .flat_map(|generic| arena.list(generic.bounds).iter().copied());
    declared
        .chain(predicate_bounds(arena, src, predicates, name))
        .collect()
}

/// Whether two parameter names read from source are the same parameter: equal text, and for an anonymous `impl Trait` parameter the same token.
pub(super) fn same_param(a: &str, b: &str) -> bool {
    a == b && (a != "impl" || std::ptr::eq(a, b))
}

/// The bounds on the one generic parameter `generic`: its own, then the where-clause bounds on its name.
pub(super) fn generic_bounds(
    arena: &Body,
    src: &Source,
    predicates: &[Predicate],
    generic: &Generic,
) -> Vec<u32> {
    let declared = arena.list(generic.bounds).iter().copied();
    declared
        .chain(predicate_bounds(
            arena,
            src,
            predicates,
            src.text(generic.name),
        ))
        .collect()
}

pub(super) fn predicate_bounds<'b>(
    arena: &'b Body,
    src: &'b Source,
    predicates: &'b [Predicate],
    name: &'b str,
) -> impl Iterator<Item = u32> + 'b {
    let named = predicates.iter().filter(move |predicate| {
        predicate
            .ty
            .is_some_and(|ty| names_param(arena, src, ty, name))
    });
    named.flat_map(|predicate| arena.list(predicate.bounds).iter().copied())
}

fn names_param(arena: &Body, src: &Source, ty: TyId, name: &str) -> bool {
    one_name(arena, src, ty) == Some(name)
}

/// The name that the type `ty` spells when it is a path of one segment with no qualified self, as a type parameter is.
pub(super) fn one_name<'s>(arena: &Body, src: &'s Source, ty: TyId) -> Option<&'s str> {
    let SyntaxTy::Path(path) = *arena.ty(ty) else {
        return None;
    };
    let path = arena.path(path);
    match arena.list(path.segments) {
        [segment] if path.qself.is_none() && arena.segments[*segment as usize].args.is_none() => {
            Some(src.text(arena.segments[*segment as usize].name))
        }
        _ => None,
    }
}

impl<'a> Infer<'_, 'a> {
    /// Whether trait method `member` says `where Self: Sized`, which keeps it out of the trait's vtable.
    pub(crate) fn needs_sized_self(&mut self, member: ItemRef) -> Result<bool> {
        let (sig, src, home) = (
            self.cx.signature(member)?,
            &self.cx.file(member).source,
            self.cx.module_of(member)?,
        );
        let Some(sized) = self.cx.lang_item("sized") else {
            return Ok(false);
        };
        let bounds: Vec<u32> = predicate_bounds(&sig.body, src, &sig.predicates, "Self").collect();
        self.in_source(src, |infer| {
            Ok(bounds.into_iter().any(|bound| {
                infer
                    .bound_trait_at(&sig.body, bound, home)
                    .is_some_and(|(of, _)| of == sized)
            }))
        })
    }

    /// The frame of the type item or trait `item` with its type parameters `params` set to `args`, `Self` as `self_ty`, and the bounds of `bounds`.
    pub(super) fn item_frame(
        &mut self,
        item: ItemRef,
        (params, args): (&[Generic], &[Ty]),
        (self_ty, bounds): (Option<Ty>, Option<ItemRef>),
    ) -> Result<Frame<'a>> {
        let file = self.cx.file(item);
        let generics = named_args(&file.source, params, args);
        Ok(Frame {
            src: &file.source,
            home: self.cx.module_of(item)?,
            generics,
            self_ty,
            block: None,
            item: bounds,
            root: item.declaring_body(),
        })
    }

    /// The frame of function `item` at `substs`: the type parameters of its impl, then its own.
    pub fn frame(&mut self, item: ItemRef, substs: &[Ty]) -> Result<Frame<'a>> {
        let sig = self.cx.signature(item)?;
        let file = self.cx.file(item);
        let home = self.cx.module_of(item)?;
        let (mut generics, self_ty, rest) = self.parent_frame(item, substs)?;
        generics.extend(
            type_params(&sig.generics)
                .map(|generic| file.source.text(generic.name))
                .zip(rest.iter().copied()),
        );
        let block = self.cx.owner_impl(item);
        Ok(Frame {
            src: &file.source,
            home,
            generics,
            self_ty,
            block,
            item: Some(item),
            root: item.declaring_body(),
        })
    }

    fn parent_frame<'s>(
        &mut self,
        item: ItemRef,
        substs: &'s [Ty],
    ) -> Result<(Vec<(&'a str, Ty)>, Option<Ty>, &'s [Ty])> {
        if let Some(block) = self.cx.owner_impl(item) {
            let count = self.impl_params(block)?;
            if substs.len() < count {
                bail!(
                    "{} needs {count} impl type arguments, {} given",
                    self.cx.name(item),
                    substs.len()
                );
            }
            let (outer, rest) = substs.split_at(count);
            let (generics, self_ty) = self.impl_frame(block, outer)?;
            return Ok((generics, Some(self_ty), rest));
        }
        let Some(of) = self.cx.owner_trait(item) else {
            return Ok((Vec::new(), None, substs));
        };
        let def = self.cx.trait_generics(of)?;
        let count = 1 + type_params(&def.1.params).count();
        if substs.len() < count {
            bail!(
                "{} needs `Self` and the trait's type arguments",
                self.cx.name(item)
            );
        }
        let (outer, rest) = substs.split_at(count);
        let src = &self.cx.file(of).source;
        let generics = type_params(&def.1.params)
            .map(|generic| src.text(generic.name))
            .zip(outer[1..].iter().copied())
            .collect();
        Ok((generics, Some(outer[0]), rest))
    }

    /// How many type arguments impl `block` takes.
    pub fn impl_params(&mut self, block: ImplRef) -> Result<usize> {
        Ok(type_params(&self.cx.impl_header_ref(block)?.generics).count())
    }

    /// The type parameters of impl `block` set to `args`, and its self type at them.
    pub fn impl_frame(&mut self, block: ImplRef, args: &[Ty]) -> Result<(Vec<(&'a str, Ty)>, Ty)> {
        let header = self.cx.impl_header(block)?;
        let generics = named_args(&self.cx.impl_file(block).source, &header.generics, args);
        let self_ty = self.impl_self_ty(block, args)?;
        Ok((generics, self_ty))
    }

    pub(super) fn cached_impl_self(&mut self, block: ImplRef, args: &[Ty]) -> Option<Ty> {
        self.generic((Form::Impl(block), args.len()), |infer, params| {
            Ok(Arc::from(vec![vec![infer.impl_self(block, params)?]]))
        })
        .map(|form| self.instantiate(form[0][0], args))
    }

    pub(super) fn impl_self_ty(&mut self, block: ImplRef, args: &[Ty]) -> Result<Ty> {
        match self.cached_impl_self(block, args) {
            Some(ty) => Ok(ty),
            None => self.impl_self(block, args),
        }
    }

    /// The self type of impl `block` with its type parameters set to `args`, lowered from its header.
    fn impl_self(&mut self, block: ImplRef, args: &[Ty]) -> Result<Ty> {
        let header = self.cx.impl_header(block)?;
        let frame = self.impl_frame_of(block, args, None)?;
        self.with_frame(frame, |infer| infer.lower_ty(&header.body, header.self_ty))
    }

    /// The types of `form` for `count` type arguments in generic form, lowered once by `lower` with placeholder variables as the arguments, or none when lowering it here could differ or needs the arguments themselves.
    pub(super) fn generic(
        &mut self,
        (form, count): (Form, usize),
        lower: impl FnOnce(&mut Infer<'_, 'a>, &[Ty]) -> Result<Fields>,
    ) -> Option<Fields> {
        if !self.shared_here(form.root()) {
            return None;
        }
        if let Some(found) = self.cx.store.lookups.forms.get(&(form, count)) {
            return found;
        }
        if self.cx.form_stack.contains(&(form, count)) {
            return None;
        }
        let before = self.cx.quiet_mark();
        self.cx.form_stack.push((form, count));
        let found = self.lower_generic(count, lower);
        self.cx.form_stack.pop();
        if self.cx.quiet_mark() == before {
            self.cx
                .store
                .lookups
                .forms
                .insert((form, count), found.clone());
        }
        found
    }

    /// What `lower` gives with `count` placeholder variables as the type arguments, run apart from any body, when it asked for nothing and left no pending query, hidden type, or new or bound variable.
    fn lower_generic(
        &mut self,
        count: usize,
        lower: impl FnOnce(&mut Infer<'_, 'a>, &[Ty]) -> Result<Fields>,
    ) -> Option<Fields> {
        let (body, sig) = (Body::default(), Signature::default());
        let (src, home, frames) = (self.src, self.home, self.frames);
        let mut infer = Infer::start(self.cx, (&body, &sig, src), home);
        infer.frames = frames;
        let before = infer.cx.quiet_mark();
        let params: Vec<Ty> = (0..count)
            .map(|index| infer.cx.types.intern(Kind::Param(index as u16)))
            .collect();
        let found = lower(&mut infer, &params).ok()?;
        let clean = infer.cx.quiet_mark() == before
            && infer.backlog() == 0
            && infer.hidden.is_empty()
            && infer.vars.is_empty();
        clean.then_some(found)
    }

    /// Whether lowering a header that the body of `root` declares, or no body when none, gives here what it gives apart from any body: no block items, const fn arguments, constants being evaluated or selection in progress can reach it, and this body defines no hidden type that it may name.
    pub(super) fn shared_here(&self, root: Option<ItemRef>) -> bool {
        if self.bodiless() {
            return true;
        }
        let quiet = self.items.is_empty()
            && self.const_args.is_empty()
            && self.evaluating.is_empty()
            && self.selecting.is_empty();
        quiet
            && root.is_none()
            && self
                .instance
                .as_ref()
                .is_none_or(|(at, _)| !self.cx.has_attr(*at, "define_opaque"))
    }

    /// `ty` of a generic form with each rigid parameter `index` replaced by `args[index]`.
    pub(super) fn instantiate(&self, ty: Ty, args: &[Ty]) -> Ty {
        instantiate_ty(&self.cx.types, ty, args)
    }

    /// The headers whose generic parameters and where clauses the frame's type parameters come from: the item's own, its impl's, and its trait's.
    pub(super) fn headers(&mut self) -> Result<Vec<(Header, &'a Source, ModRef)>> {
        let mut headers = Vec::new();
        if let Some(item) = self.frame_item {
            headers.push((
                self.item_header(item)?,
                &self.cx.file(item).source,
                self.cx.module_of(item)?,
            ));
        }
        if let Some(block) = self.block {
            headers.push((
                Header::Impl(self.cx.impl_header(block)?),
                &self.cx.impl_file(block).source,
                self.cx.impl_module(block)?,
            ));
        } else if let Some(of) = self.frame_item.and_then(|item| self.cx.owner_trait(item)) {
            headers.push((
                Header::Generics(self.cx.trait_generics(of)?),
                &self.cx.file(of).source,
                self.cx.module_of(of)?,
            ));
        }
        Ok(headers)
    }

    fn item_header(&mut self, item: ItemRef) -> Result<Header> {
        Ok(match self.cx.item(item).1.kind {
            ItemKind::Struct | ItemKind::Enum | ItemKind::Union => {
                Header::Adt(self.cx.adt_def(item)?)
            }
            ItemKind::Type => Header::Generics(self.cx.alias_def(item)?.generics.clone()),
            ItemKind::Trait => Header::Generics(self.cx.trait_generics(item)?),
            _ => Header::Fn(self.cx.signature(item)?),
        })
    }

    /// The declared type and the value of the const parameter `name` of the frame, when it has one.
    pub(super) fn const_param(&mut self, name: &str) -> Result<Option<(Ty, Ty)>> {
        let Some(&(_, value)) = self.generics.iter().find(|(generic, _)| *generic == name) else {
            return Ok(None);
        };
        for (header, src, home) in self.headers()? {
            let (arena, generics, _) = header.parts();
            let declared = generics
                .iter()
                .find(|generic| src.text(generic.name) == name)
                .map(|generic| generic.kind);
            if let Some(GenericKind::Const(ty)) = declared {
                return Ok(Some((
                    self.in_source_home(src, home, |infer| infer.lower_ty(arena, ty))?,
                    value,
                )));
            }
        }
        Ok(None)
    }

    /// Runs `run` with names read through `frame`, which does not see the items of the body's open blocks when it reads another item's header.
    pub fn with_frame<T>(
        &mut self,
        frame: Frame<'a>,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if self.frames == crate::RECURSION_LIMIT {
            let item = frame.item.map_or("an item", |item| self.cx.name(item));
            anyhow::bail!("reached the recursion limit while expanding {item}");
        }
        let foreign = frame.item != self.frame_item || frame.block != self.block;
        let saved = self.swap_frame(frame);
        let items = if foreign {
            std::mem::take(&mut self.items)
        } else {
            Vec::new()
        };
        self.frames += 1;
        let result = run(self);
        self.frames -= 1;
        if foreign {
            self.items = items;
        }
        self.swap_frame(saved);
        result
    }

    /// Runs `run` in the current frame with token text read from `src`, the source of the syntax it lowers.
    pub(super) fn in_source_home<T>(
        &mut self,
        src: &'a Source,
        home: ModRef,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if std::ptr::eq(self.src, src) && self.home == home {
            return run(self);
        }
        let frame = Frame {
            src,
            home,
            generics: self.generics.clone(),
            self_ty: self.self_ty,
            block: self.block,
            item: self.frame_item,
            root: self.root,
        };
        self.with_frame(frame, run)
    }

    pub(super) fn in_source<T>(
        &mut self,
        src: &'a Source,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.in_source_home(src, self.home, run)
    }

    /// Reads names through `frame` from now on, and returns the frame it replaces.
    pub fn swap_frame(&mut self, frame: Frame<'a>) -> Frame<'a> {
        let old = Frame {
            src: self.src,
            home: self.home,
            generics: std::mem::take(&mut self.generics),
            self_ty: self.self_ty,
            block: self.block,
            item: self.frame_item,
            root: self.root,
        };
        (
            self.src,
            self.home,
            self.generics,
            self.self_ty,
            self.block,
            self.frame_item,
            self.root,
        ) = (
            frame.src,
            frame.home,
            frame.generics,
            frame.self_ty,
            frame.block,
            frame.item,
            frame.root,
        );
        old
    }

    /// The parameter and return types of the function `item` at `substs`, its receiver first.
    pub fn fn_types(&mut self, item: ItemRef, substs: &[Ty]) -> Result<(Vec<Ty>, Ty)> {
        if super::adt::is_ctor(self.cx, item) {
            let (variant, args) = super::adt::ctor_parts(self.cx, substs)?;
            let fields = self.adt_fields(item, args)?[variant as usize].clone();
            return Ok((fields, self.cx.types.adt(item, args)));
        }
        let sig = self.cx.signature(item)?;
        if !sig.opaque
            && let Some(types) = self.fn_form(item, &sig, substs)
        {
            return Ok(types);
        }
        let frame = self.frame(item, substs)?;
        let (types, opaque) = self.with_frame(frame, |infer| {
            let hidden_len = infer.hidden.len();
            let types = infer.sig_types(&sig)?;
            infer.hidden.truncate(hidden_len);
            let opaque = if sig.opaque {
                Some(infer.foreign_opaque(item, substs, &sig, types.1)?)
            } else {
                None
            };
            Ok((types, opaque))
        })?;
        if let Some(opaque) = opaque {
            self.opaque_ret(opaque)?;
        }
        Ok(types)
    }

    fn foreign_opaque(
        &mut self,
        item: ItemRef,
        substs: &[Ty],
        sig: &Signature,
        ret: Ty,
    ) -> Result<super::opaque::Opaque> {
        Ok(super::opaque::Opaque {
            item,
            substs: substs.to_vec(),
            ret,
            sig: self.ret_fn_sig(sig)?,
            bounds: self.ret_bounds(sig, ret)?,
            bindings: self.ret_bindings(sig)?,
            output: self.async_output(sig)?,
        })
    }

    /// The types of the function `item` at `substs` from its form lowered once, when the signature `sig` lowers the same way for every caller.
    fn fn_form(&mut self, item: ItemRef, sig: &Signature, substs: &[Ty]) -> Option<(Vec<Ty>, Ty)> {
        let form = self.generic((Form::Fn(item), substs.len()), |infer, args| {
            let frame = infer.frame(item, args)?;
            let (params, ret) = infer.with_frame(frame, |infer| infer.sig_types(sig))?;
            Ok(Arc::from(vec![params, vec![ret]]))
        })?;
        let params = form[0]
            .iter()
            .map(|&ty| self.instantiate(ty, substs))
            .collect();
        Some((params, self.instantiate(form[1][0], substs)))
    }

    /// The output type that the async fn `sig` declares.
    fn async_output(&mut self, sig: &Signature) -> Result<Option<Ty>> {
        if !sig.is_async {
            return Ok(None);
        }
        match sig.ret {
            Some(ty) => self.lower_ty(&sig.body, ty).map(Some),
            None => Ok(Some(self.cx.types.unit())),
        }
    }

    /// The parameter types of `sig`, its receiver first, and its return type.
    pub fn sig_types(&mut self, sig: &Signature) -> Result<(Vec<Ty>, Ty)> {
        let mut params = Vec::new();
        if let Some((kind, _)) = sig.receiver {
            params.push(self.receiver_ty(&sig.body, kind)?);
        }
        for &(_, ty) in &sig.params {
            params.push(self.lower_ty(&sig.body, ty)?);
        }
        let ret = match sig.ret {
            _ if sig.is_async => self.fresh(Kind::Var),
            Some(ty) => self.lower_ty(&sig.body, ty)?,
            None => self.cx.types.unit(),
        };
        Ok((params, ret))
    }

    /// The type of a `self` parameter of `kind`.
    pub fn receiver_ty(&mut self, arena: &Body, kind: SelfKind) -> Result<Ty> {
        let Some(self_ty) = self.self_ty else {
            bail!("`self` outside an impl")
        };
        Ok(match kind {
            SelfKind::Value => self_ty,
            SelfKind::Ref => self.cx.types.intern(Kind::Ref(Mut::Not, self_ty)),
            SelfKind::RefMut => self.cx.types.intern(Kind::Ref(Mut::Mut, self_ty)),
            SelfKind::Typed(ty) => return self.lower_ty(arena, ty),
        })
    }

    /// The inherent member `name` of type `ty`, with the type arguments of the impl that holds it.
    pub fn inherent_member(
        &mut self,
        ty: Ty,
        name: &str,
    ) -> Result<(Option<(ItemRef, Vec<Ty>)>, Option<(ItemRef, Vec<Ty>)>)> {
        let ty = self.resolve(ty);
        let Some(head) = head(self.cx.types.kind(ty)) else {
            return Ok((None, None));
        };
        let mut fallback = None;
        for block in self.cx.inherent(head) {
            let Some(member) = self.cx.member(block, name) else {
                continue;
            };
            if !self.cx.member_visible(member, self.home)? {
                continue;
            }
            if let Some(args) = self.trial(|infer| Ok(infer.match_impl(block, ty)))? {
                if self.probe(|infer| infer.bounds_hold(block, &args, 0))? {
                    return Ok((Some((member, args)), None));
                }
                if fallback.is_none() {
                    fallback = Some((member, args));
                }
            }
        }
        Ok((None, fallback))
    }

    /// Fresh type arguments for impl `block` that make its self type `ty`, or none when no arguments do.
    pub fn match_impl(&mut self, block: ImplRef, ty: Ty) -> Option<Vec<Ty>> {
        let count = self.impl_params(block).ok()?;
        let args: Vec<Ty> = (0..count).map(|_| self.fresh(Kind::Var)).collect();
        let self_ty = self.impl_self_ty(block, &args).ok()?;
        self.unifies(self_ty, ty).then_some(args)
    }

    fn collect_header_traits(&mut self, item: ItemRef) -> Result<Vec<ItemRef>> {
        self.frame_item = Some(item);
        self.block = self.cx.owner_impl(item);
        let mut direct = Vec::new();
        direct.extend(self.cx.owner_trait(item));
        direct.extend(self.block.and_then(|block| self.cx.impl_trait(block)));
        for (header, src, home) in self.headers()? {
            let (arena, generics, predicates) = header.parts();
            let bounds: Vec<u32> = type_params(generics)
                .flat_map(|g| arena.list(g.bounds).iter().copied())
                .chain(
                    predicates
                        .iter()
                        .flat_map(|p| arena.list(p.bounds).iter().copied()),
                )
                .collect();
            let found = self.in_source_home(src, home, |inner| {
                Ok(bounds
                    .into_iter()
                    .filter_map(|b| inner.bound_trait_at(arena, b, home))
                    .map(|(of, _)| of)
                    .collect::<Vec<_>>())
            })?;
            direct.extend(found);
        }
        self.implied_traits(direct)
    }
}

/// The traits declared in `item`'s header and any enclosing impl or trait header, with every supertrait they imply.
pub fn header_bound_traits(cx: &mut super::super::Context<'_>, item: ItemRef) -> Vec<ItemRef> {
    use crate::outline::item::ItemKind;
    if !matches!(
        cx.item(item).1.kind,
        ItemKind::Fn | ItemKind::Struct | ItemKind::Enum | ItemKind::Union | ItemKind::Type
    ) {
        return Vec::new();
    }
    super::detached(cx, item, |infer| infer.collect_header_traits(item)).unwrap_or_default()
}
