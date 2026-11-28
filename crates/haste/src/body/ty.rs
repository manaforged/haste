use anyhow::Result;
use rustc_lexer::TokenKind;

use super::cursor::{Cursor, SmallIds};
use super::path::Style;
use super::{Ty, TyId};
use crate::outline::rules::Frag;
use crate::outline::source::opens;

impl Cursor<'_> {
    /// Parses a type, with `+` bounds after a bare trait path.
    pub fn ty(&mut self) -> Result<TyId> {
        let start = self.at;
        let first = self.ty_no_bounds()?;
        if self.punct("+")
            && let Ty::Path(path) = self.body.tys[first.0 as usize]
            && self.body.path(path).qself.is_none()
        {
            self.at = start;
            let bounds = self.bounds()?;
            return Ok(self.push_ty(Ty::DynTrait(bounds)));
        }
        if self.punct("+") && matches!(self.body.tys[first.0 as usize], Ty::Paren(_)) {
            self.at += 1;
            self.bounds()?;
        }
        Ok(first)
    }

    /// Parses a type that stops before `+`, and at the end of a `ty` fragment that a macro passed in.
    pub fn ty_no_bounds(&mut self) -> Result<TyId> {
        if let Some((end, Frag::Ty)) = self.src.opaque_at(self.at)
            && end < self.end
        {
            let outer = std::mem::replace(&mut self.end, end);
            let ty = self.ty_unbounded();
            self.end = outer;
            return ty;
        }
        self.ty_unbounded()
    }

    fn ty_unbounded(&mut self) -> Result<TyId> {
        match self.kind() {
            TokenKind::OpenParen => self.paren_ty(),
            TokenKind::OpenBracket => self.bracket_ty(),
            TokenKind::Bang => {
                self.at += 1;
                Ok(self.push_ty(Ty::Never))
            }
            TokenKind::And => self.ref_ty(),
            TokenKind::Star => {
                self.at += 1;
                let mutable = self.eat_word("mut");
                if !mutable {
                    self.eat_word("const");
                }
                let ty = self.ty_no_bounds()?;
                Ok(self.push_ty(Ty::Ptr { mutable, ty }))
            }
            TokenKind::Question | TokenKind::Lifetime { .. } => {
                let bounds = self.bounds()?;
                Ok(self.push_ty(Ty::DynTrait(bounds)))
            }
            TokenKind::Ident => self.ident_ty(),
            _ => self.path_ty(),
        }
    }

    fn ident_ty(&mut self) -> Result<TyId> {
        match self.src.text(self.at) {
            "_" => {
                self.at += 1;
                Ok(self.push_ty(Ty::Infer))
            }
            "impl" => {
                let at = self.at;
                self.at += 1;
                let bounds = self.bounds()?;
                Ok(self.push_ty(Ty::ImplTrait(at, bounds)))
            }
            "dyn" => {
                self.at += 1;
                let bounds = self.bounds()?;
                Ok(self.push_ty(Ty::DynTrait(bounds)))
            }
            "fn" | "unsafe" | "extern" | "safe" => self.fn_ty(),
            "for" if self.punct_at(self.at + 1, "<") => {
                self.at += 1;
                self.angle()?;
                self.ty_no_bounds()
            }
            _ => self.path_ty(),
        }
    }

    fn path_ty(&mut self) -> Result<TyId> {
        let path = self.path(Style::Type)?;
        if self.punct("!") && opens(self.kind_at(self.at + 1)) {
            self.at += 1;
            let open = self.group();
            return Ok(self.push_ty(Ty::Macro { path, open }));
        }
        let ty = self.push_ty(Ty::Path(path));
        if self.is_word("is") {
            self.at += 1;
            let pat = self.pat_no_alt()?;
            return Ok(self.push_ty(Ty::Pat(ty, pat)));
        }
        Ok(ty)
    }

    fn ref_ty(&mut self) -> Result<TyId> {
        self.at += 1;
        let lifetime = self.lifetime();
        let mutable = self.eat_word("mut");
        let ty = self.ty_no_bounds()?;
        Ok(self.push_ty(Ty::Ref {
            lifetime,
            mutable,
            ty,
        }))
    }

    fn paren_ty(&mut self) -> Result<TyId> {
        let open = self.at;
        let (types, trailing) = self.inside(open, |cursor| {
            let mut types = SmallIds::new();
            let mut trailing = false;
            while !cursor.done() {
                types.push(cursor.ty()?.0);
                trailing = cursor.eat(",");
                if !trailing {
                    break;
                }
            }
            Ok((types, trailing))
        })?;
        let slice = types.as_slice();
        if slice.len() == 1 && !trailing {
            return Ok(self.push_ty(Ty::Paren(TyId(slice[0]))));
        }
        let list = self.list(slice);
        Ok(self.push_ty(Ty::Tuple(list)))
    }

    fn bracket_ty(&mut self) -> Result<TyId> {
        let open = self.at;
        let (element, len) = self.inside(open, |cursor| {
            let element = cursor.ty()?;
            let len = if cursor.eat(";") {
                Some(cursor.expr()?)
            } else {
                None
            };
            Ok((element, len))
        })?;
        Ok(self.push_ty(match len {
            Some(len) => Ty::Array(element, len),
            None => Ty::Slice(element),
        }))
    }

    fn fn_ty(&mut self) -> Result<TyId> {
        let is_unsafe = self.fn_qualifiers()?;
        let open = self.expect_kind(TokenKind::OpenParen)?;
        self.at = open;
        let mut variadic = false;
        let params = self.comma_list(open, |cursor| cursor.fn_param(&mut variadic))?;
        let ret = if self.eat("->") {
            Some(self.ty_no_bounds()?)
        } else {
            None
        };
        Ok(self.push_ty(Ty::Fn {
            params,
            ret,
            variadic,
            is_unsafe,
        }))
    }

    fn fn_qualifiers(&mut self) -> Result<bool> {
        let mut is_unsafe = false;
        while !self.eat_word("fn") {
            if self.eat_word("extern") {
                if matches!(self.kind(), TokenKind::Literal { .. }) {
                    self.at += 1;
                }
            } else if self.eat_word("unsafe") {
                is_unsafe = true;
            } else if !self.eat_word("safe") {
                return self.fail("expected `fn`");
            }
        }
        Ok(is_unsafe)
    }

    fn fn_param(&mut self, variadic: &mut bool) -> Result<u32> {
        self.skip_attrs()?;
        if self.eat("...") {
            *variadic = true;
            return Ok(self.push_ty(Ty::Infer).0);
        }
        let named = (self.ident() || self.word() == "_")
            && self.punct_at(self.at + 1, ":")
            && !self.punct_at(self.at + 1, "::");
        if named {
            self.at += 2;
        }
        Ok(self.ty()?.0)
    }
}
