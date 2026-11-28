use anyhow::Result;
use rustc_lexer::TokenKind;

use crate::outline::source::{Source, opens};

use super::cursor::Cursor;
use super::{Body, List, PatId, TyId};

/// What kind of generic parameter a declaration has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenericKind {
    Type,
    Lifetime,
    Const(TyId),
}

/// One generic parameter: its name token, kind, bounds and default.
#[derive(Clone, Copy, Debug)]
pub struct Generic {
    pub name: u32,
    pub kind: GenericKind,
    pub bounds: List,
    pub default: Option<TyId>,
    /// The tokens of the parameter and its bounds, before any default.
    pub span: (u32, u32),
}

/// One where-clause predicate: a type or lifetime and its bounds.
#[derive(Clone, Copy, Debug)]
pub struct Predicate {
    pub ty: Option<TyId>,
    pub lifetime: Option<u32>,
    pub bounds: List,
}

/// How a method takes `self`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfKind {
    Value,
    Ref,
    RefMut,
    Typed(TyId),
}

/// A function header: generics, parameters, return type and where clause, in its own arena.
#[derive(Debug, Default)]
pub struct Signature {
    pub body: Body,
    pub generics: Vec<Generic>,
    pub receiver: Option<(SelfKind, bool)>,
    pub receiver_lifetime: Option<u32>,
    pub params: Vec<(PatId, TyId)>,
    pub ret: Option<TyId>,
    pub predicates: Vec<Predicate>,
    pub variadic: bool,
    /// Whether the return type holds `impl Trait`, which the body's value decides.
    pub opaque: bool,
    /// Whether the function is `async`, so it returns a future of its declared return type.
    pub is_async: bool,
    /// Whether the function header carries `unsafe`.
    pub is_unsafe: bool,
    /// Whether the function header carries `safe` (e.g. inside an `unsafe extern` block).
    pub is_safe: bool,
    /// Whether the function carries `#[rustc_deprecated_safe_2024(...)]`, allowing safe calls before Edition 2024.
    pub deprecated_safe_2024: bool,
    /// The first token of each parameter's pattern.
    pub param_starts: Vec<u32>,
}

/// Generic parameters and a where clause, for items other than functions.
#[derive(Debug, Default)]
pub struct Generics {
    pub params: Vec<Generic>,
    pub predicates: Vec<Predicate>,
    /// The supertrait bounds of a trait, after its `:`.
    pub supers: List,
}

impl Cursor<'_> {
    /// Parses `<...>` generic parameters when they open here.
    pub fn generic_params(&mut self) -> Result<Vec<Generic>> {
        let mut params = Vec::new();
        if !self.eat("<") {
            return Ok(params);
        }
        while !self.punct(">") {
            self.skip_attrs()?;
            params.push(self.generic_param()?);
            if !self.eat(",") {
                break;
            }
        }
        self.expect(">")?;
        Ok(params)
    }

    fn generic_param(&mut self) -> Result<Generic> {
        let start = self.at;
        if let Some(name) = self.lifetime() {
            let bounds = if self.eat(":") {
                self.bounds()?
            } else {
                List::default()
            };
            return Ok(Generic {
                name,
                kind: GenericKind::Lifetime,
                bounds,
                default: None,
                span: (start, self.at),
            });
        }
        if self.eat_word("const") {
            let name = self.name()?;
            self.expect(":")?;
            let ty = self.ty()?;
            let span = (start, self.at);
            let default = if self.eat("=") {
                Some(self.const_default()?)
            } else {
                None
            };
            return Ok(Generic {
                name,
                kind: GenericKind::Const(ty),
                bounds: List::default(),
                default,
                span,
            });
        }
        let name = self.name()?;
        let bounds = if self.eat(":") {
            self.bounds()?
        } else {
            List::default()
        };
        let span = (start, self.at);
        let default = if self.eat("=") {
            Some(self.ty()?)
        } else {
            None
        };
        Ok(Generic {
            name,
            kind: GenericKind::Type,
            bounds,
            default,
            span,
        })
    }

    fn const_default(&mut self) -> Result<TyId> {
        let value = if self.kind() == TokenKind::OpenBrace {
            self.block_expr(None, super::BlockKind::Plain)?
        } else {
            self.unary_operand()?
        };
        Ok(self.push_ty(super::Ty::Const(value)))
    }

    /// Parses a `where` clause when one starts here.
    pub fn where_clause(&mut self) -> Result<Vec<Predicate>> {
        let mut predicates = Vec::new();
        if !self.eat_word("where") {
            return Ok(predicates);
        }
        while !self.done()
            && !matches!(self.kind(), TokenKind::OpenBrace)
            && !self.punct(";")
            && !self.punct("=")
        {
            predicates.push(self.predicate()?);
            if !self.eat(",") {
                break;
            }
        }
        Ok(predicates)
    }

    fn predicate(&mut self) -> Result<Predicate> {
        if let Some(lifetime) = self.lifetime() {
            self.expect(":")?;
            return Ok(Predicate {
                ty: None,
                lifetime: Some(lifetime),
                bounds: self.bounds()?,
            });
        }
        if self.is_word("for") && self.punct_at(self.at + 1, "<") {
            self.at += 1;
            self.angle()?;
        }
        let ty = self.ty()?;
        self.expect(":")?;
        Ok(Predicate {
            ty: Some(ty),
            lifetime: None,
            bounds: self.bounds()?,
        })
    }

    fn receiver(&mut self) -> Result<Option<(SelfKind, bool, Option<u32>)>> {
        let at = self.at;
        let reference = self.punct("&");
        let lifetime = if reference {
            self.at += 1;
            self.lifetime()
        } else {
            None
        };
        let mutable = self.eat_word("mut");
        if !self.is_word("self") || self.punct_at(self.at + 1, "::") {
            self.at = at;
            return Ok(None);
        }
        self.at += 1;
        let kind = match (reference, mutable) {
            (true, true) => SelfKind::RefMut,
            (true, false) => SelfKind::Ref,
            _ if self.eat(":") => SelfKind::Typed(self.ty()?),
            _ => SelfKind::Value,
        };
        Ok(Some((kind, mutable && !reference, lifetime)))
    }

    fn fn_params(&mut self, sig: &mut Signature) -> Result<()> {
        let open = self.expect_kind(TokenKind::OpenParen)?;
        self.at = open;
        let mut params = Vec::new();
        let mut receiver = None;
        let mut variadic = false;
        let mut starts = Vec::new();
        self.comma_list(open, |cursor| {
            let attrs = cursor.skip_attrs()?;
            if receiver.is_none()
                && params.is_empty()
                && let Some(found) = cursor.receiver()?
            {
                receiver = Some(found);
                return Ok(0);
            }
            if cursor.eat("...") {
                variadic = true;
                return Ok(0);
            }
            let start = cursor.at;
            let pat = cursor.pat_no_alt()?;
            cursor.expect(":")?;
            let ty = cursor.ty()?;
            if !cursor.configured_out(attrs) {
                starts.push(start);
                params.push((pat, ty));
            }
            Ok(0)
        })?;
        sig.params = params;
        sig.receiver = receiver.map(|(kind, mutable, _)| (kind, mutable));
        sig.receiver_lifetime = receiver.and_then(|(_, _, lt)| lt);
        sig.variadic = variadic;
        sig.param_starts = starts;
        Ok(())
    }
}

fn has_outer_attr(src: &Source, from: u32, to: u32, wanted: &str) -> bool {
    let mut at = from;
    while at < to {
        if src.kind(at) == TokenKind::Pound {
            at += 1;
            let inner = src.text(at) == "!";
            if inner {
                at += 1;
            }
            if src.kind(at) == TokenKind::OpenBracket {
                if !inner
                    && matches!(src.kind(at + 1), TokenKind::Ident)
                    && src.text(at + 1) == wanted
                {
                    return true;
                }
                at = src.pair(at) + 1;
                continue;
            }
        }
        at += 1;
    }
    false
}

/// Parses the header of the function item whose tokens run from `from` to `to` in `src` with `config`.
pub fn signature(src: &Source, from: u32, to: u32, config: super::Config<'_>) -> Result<Signature> {
    let mut cursor = Cursor::new(src, from, to);
    cursor.config = config;
    let deprecated_safe_2024 = cursor.skip_attrs()?.is_some_and(|(attr_from, attr_to)| {
        has_outer_attr(src, attr_from, attr_to, "rustc_deprecated_safe_2024")
    });
    let mut is_async = false;
    let mut is_unsafe = false;
    let mut is_safe = false;
    while !cursor.done() && !cursor.is_word("fn") {
        is_async |= cursor.is_word("async");
        is_unsafe |= cursor.is_word("unsafe");
        is_safe |= cursor.is_word("safe");
        cursor.at += if matches!(cursor.kind(), TokenKind::OpenParen | TokenKind::OpenBracket) {
            cursor.src.pair(cursor.at) + 1 - cursor.at
        } else {
            1
        };
    }
    cursor.at += 1;
    cursor.name()?;
    let mut sig = Signature::default();
    sig.generics = cursor.generic_params()?;
    let first = cursor.body.tys.len();
    cursor.fn_params(&mut sig)?;
    for ty in &cursor.body.tys[first..] {
        if let super::Ty::ImplTrait(name, bounds) = *ty {
            sig.generics.push(Generic {
                name,
                kind: GenericKind::Type,
                bounds,
                default: None,
                span: (name, name + 1),
            });
        }
    }
    let ret_first = cursor.body.tys.len();
    sig.ret = if cursor.eat("->") {
        Some(cursor.ty()?)
    } else {
        None
    };
    sig.opaque = is_async
        || cursor.body.tys[ret_first..]
            .iter()
            .any(|ty| matches!(ty, super::Ty::ImplTrait(..)));
    sig.is_async = is_async;
    sig.is_unsafe = is_unsafe;
    sig.is_safe = is_safe;
    sig.deprecated_safe_2024 = deprecated_safe_2024;
    sig.predicates = cursor.where_clause()?;
    sig.body = cursor.body;
    Ok(sig)
}

/// Parses the generics and where clause of an item whose generics open at token `at`, parsing no further than `to`.
pub fn generics(src: &Source, at: u32, to: u32) -> Result<(Body, Generics)> {
    let mut cursor = Cursor::new(src, at, to);
    let params = cursor.generic_params()?;
    let supers = if cursor.eat(":") {
        cursor.bounds()?
    } else {
        List::default()
    };
    let predicates = cursor.where_clause()?;
    let supers = cursor.with_self_bounds(supers, &predicates);
    Ok((
        cursor.body,
        Generics {
            params,
            predicates,
            supers,
        },
    ))
}

impl Cursor<'_> {
    /// `supers` with the bounds of each `Self: ...` predicate in `predicates`, which rustc reads as supertraits.
    fn with_self_bounds(&mut self, supers: List, predicates: &[Predicate]) -> List {
        let mut bounds = self.body.list(supers).to_vec();
        let before = bounds.len();
        for predicate in predicates
            .iter()
            .filter(|predicate| predicate.ty.is_some_and(|ty| self.is_self_ty(ty)))
        {
            bounds.extend_from_slice(self.body.list(predicate.bounds));
        }
        if bounds.len() == before {
            supers
        } else {
            self.list(&bounds)
        }
    }

    fn is_self_ty(&self, ty: TyId) -> bool {
        let super::Ty::Path(path) = *self.body.ty(ty) else {
            return false;
        };
        let path = self.body.path(path);
        let [only] = self.body.list(path.segments) else {
            return false;
        };
        let segment = &self.body.segments[*only as usize];
        path.qself.is_none()
            && !path.global
            && segment.args.is_none()
            && self.src.text(segment.name) == "Self"
    }
}

/// An impl header: generics, the trait it implements if any, the self type and the where clause, in its own arena.
#[derive(Debug)]
pub struct ImplHeader {
    pub body: Body,
    pub generics: Vec<Generic>,
    pub negative: bool,
    pub trait_ref: Option<TyId>,
    pub self_ty: TyId,
    pub predicates: Vec<Predicate>,
}

/// Parses the header of the impl item whose tokens run from `from` to `to` in `src`.
pub fn impl_header(src: &Source, from: u32, to: u32) -> Result<ImplHeader> {
    let mut cursor = Cursor::new(src, from, to);
    while !cursor.done() && !cursor.is_word("impl") {
        cursor.at += 1;
    }
    cursor.at += 1;
    let generics = cursor.generic_params()?;
    cursor.eat_word("const");
    let negative = cursor.eat("!");
    let first = cursor.ty_no_bounds()?;
    let (trait_ref, self_ty) = if cursor.eat_word("for") {
        (Some(first), cursor.ty_no_bounds()?)
    } else {
        (None, first)
    };
    let predicates = cursor.where_clause()?;
    Ok(ImplHeader {
        body: cursor.body,
        generics,
        negative,
        trait_ref,
        self_ty,
        predicates,
    })
}

/// Parses the type of the constant item whose name is token `name` with `config`, as the return type of a header with no parameters.
pub fn const_signature(
    src: &Source,
    name: u32,
    to: u32,
    config: super::Config<'_>,
) -> Result<Signature> {
    let mut cursor = Cursor::new(src, name + 1, to);
    cursor.config = config;
    cursor.expect(":")?;
    let ret = cursor.ty()?;
    Ok(Signature {
        body: cursor.body,
        ret: Some(ret),
        ..Signature::default()
    })
}

/// The token after the `=` of the constant or static item whose name is token `name`, searching no further than `to`.
pub fn initializer(src: &Source, name: u32, to: u32) -> Option<u32> {
    let mut at = name + 1;
    while at < to {
        match src.kind(at) {
            TokenKind::Eq => return Some(at + 1),
            kind if opens(kind) => at = src.pair(at) + 1,
            _ => at += 1,
        }
    }
    None
}

pub fn alias_ty(src: &Source, from: u32, to: u32) -> Result<(Body, TyId, Option<u32>)> {
    let mut cursor = Cursor::new(src, from, to);
    let ty = cursor.ty()?;
    let trailing = cursor.is_word("where").then_some(cursor.at);
    let _ = cursor.where_clause()?;
    cursor.finish()?;
    Ok((cursor.body, ty, trailing))
}

pub fn parse_where_into(src: &Source, at: u32, to: u32, body: &mut Body) -> Result<Vec<Predicate>> {
    let mut cursor = Cursor::new(src, at, to);
    std::mem::swap(&mut cursor.body, body);
    let predicates = cursor.where_clause()?;
    cursor.finish()?;
    std::mem::swap(&mut cursor.body, body);
    Ok(predicates)
}
