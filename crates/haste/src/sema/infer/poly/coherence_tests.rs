use super::super::compat::check_trait_impl_block;
use super::*;
use crate::names::{Crate as NamesCrate, Names, Symbols};
use crate::outline::{Outline, Role, Root, tree::Files};
use crate::sema::{Cache, Context, impls::tests::declared_crate};
use rustc_hash::FxHashMap as HashMap;

const CORE_SRC: &str = "#![no_core]\n#[lang = \"sized\"] pub trait Sized {}\n#[lang = \"deref\"] pub trait Deref { type Target; fn deref(&self) -> &Self::Target; }\n#[lang = \"drop\"] pub trait Drop { fn drop(&mut self); }\n#[lang = \"owned_box\"] pub struct Box<T>(*const T);\n#[lang = \"fn_mut\"] pub trait FnMut<Args> { type Output; }\npub struct ForeignTy; pub struct ForeignWrap<T>(T); pub trait ForeignTr {} pub trait ForeignArg<T> {}\npub trait Conv<T> {} impl<T> Conv<T> for T {}\n";

fn check_app(tag: &str, app_src: &str) -> Result<()> {
    let dir = std::env::temp_dir().join(format!("haste_compat_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let (core_path, app_path) = (dir.join("core.rs"), dir.join("app.rs"));
    std::fs::write(&core_path, CORE_SRC).expect("core");
    std::fs::write(&app_path, app_src).expect("app");
    let syms = Symbols::default();
    let mut core_crate = declared_crate(core_path.clone());
    core_crate.env.fixed = true;
    let nc = |deps| {
        let mut c = NamesCrate::default();
        c.edition = "2021".into();
        c.eager = true;
        c.deps = deps;
        c
    };
    let root = |unit, name: &str, path| Root {
        unit,
        name: name.into(),
        path,
        role: Role::Lib,
        edition: "2021".into(),
        proc_macro: false,
    };
    let mut outline = Outline {
        roots: vec![root(0, "core", core_path), root(1, "app", app_path.clone())],
        crates: vec![core_crate, declared_crate(app_path)],
        deps: vec![Vec::new(), vec![("core".into(), 0)]],
        cache: Files::default(),
        procs: HashMap::default(),
        pins: vec![None, None],
    };
    outline.load_all().expect("load");
    let mut names = Names {
        crates: vec![nc(Vec::new()), nc(vec![(syms.intern("core"), 0)])],
        symbols: syms,
    };
    names.resolve(&mut outline).expect("resolve");
    let mut cx = Context::new(&outline, &names, Cache::default());
    let res = (0..outline.crates[1].impls.len() as u32).try_for_each(|i| {
        check_trait_impl_block(&mut cx, ImplRef::Module { krate: 1, index: i })
    });
    let _ = std::fs::remove_dir_all(&dir);
    res
}

#[test]
fn orphan_and_coherence_validation() {
    for (tag, src) in [
        (
            "orp_ff",
            "use core::{ForeignTr, ForeignTy}; impl ForeignTr for ForeignTy {}",
        ),
        ("orp_blk", "use core::ForeignTr; impl<T> ForeignTr for T {}"),
        (
            "orp_ref",
            "use core::{ForeignTr, ForeignTy}; impl ForeignTr for &ForeignTy {}",
        ),
        (
            "orp_box",
            "use core::{Box, ForeignTr, ForeignTy}; impl ForeignTr for Box<ForeignTy> {}",
        ),
        (
            "orp_wrap",
            "use core::{ForeignTr, ForeignWrap}; pub struct L; impl ForeignTr for ForeignWrap<L> {}",
        ),
        (
            "coh_dup",
            "pub struct S; pub trait T {} impl T for S {} impl T for S {}",
        ),
        (
            "coh_ovr",
            "pub struct S; pub trait T {} impl<X> T for X {} impl T for S {}",
        ),
        (
            "inh_dup",
            "pub struct S; impl S { fn f(&self) {} } impl S { fn f(&self) {} }",
        ),
        (
            "inh_ovr",
            "pub struct W<T>(T); impl<T> W<T> { fn f(&self) {} } impl W<u32> { fn f(&self) {} }",
        ),
        (
            "inh_for",
            "use core::ForeignTy; impl ForeignTy { fn f(&self) {} }",
        ),
        (
            "neg_held",
            "pub trait Foo {} pub trait L {} impl L for u32 {} impl<T: L> Foo for T {} impl Foo for u32 {}",
        ),
        (
            "neg_upstream",
            "use core::{ForeignTr, ForeignTy}; pub trait Foo {} impl<T: ForeignTr> Foo for T {} impl Foo for ForeignTy {}",
        ),
        (
            "inh_bound_held",
            "pub struct W<T>(T); pub trait L {} impl L for u32 {} impl<T: L> W<T> { fn f(&self) {} } impl W<u32> { fn f(&self) {} }",
        ),
        (
            "neg_where_held",
            "pub trait Foo {} pub trait L {} impl L for u32 {} impl<T> Foo for T where T: L {} impl Foo for u32 {}",
        ),
        (
            "up_blanket",
            "use core::Conv; pub struct L; impl<T> Conv<T> for L {}",
        ),
    ] {
        assert!(check_app(tag, src).is_err(), "expected error for {tag}");
    }
    let ok = "use core::{Box, FnMut, ForeignArg, ForeignTr, ForeignTy};\npub struct A; pub struct B; pub struct C; pub struct D; pub struct S;\npub trait LocalTr {} pub trait T<X> {} pub trait Spec { fn f(&self); } pub trait Call {}\nimpl ForeignTr for A {} impl ForeignTr for &mut B {} impl ForeignTr for Box<C> {}\nimpl ForeignArg<D> for ForeignTy {} impl LocalTr for ForeignTy {}\nimpl T<u32> for S {} impl T<i32> for S {}\nimpl<X> Spec for X { default fn f(&self) {} } impl Spec for S { fn f(&self) {} }\nimpl<F: FnMut<()>> Call for F {} impl Call for S {}\nimpl S { fn a(&self) {} } impl S { fn b(&self) {} }\n";
    check_app("ok_all", ok).expect("ok_all");
    for (tag, src) in [
        (
            "neg_local_trait",
            "pub trait Foo {} pub trait L {} impl<T: L> Foo for T {} impl Foo for u32 {}",
        ),
        (
            "neg_local_type",
            "use core::ForeignTr; pub trait Foo {} pub struct M; impl<T: ForeignTr> Foo for T {} impl Foo for M {}",
        ),
        (
            "inh_bound_ok",
            "pub struct W<T>(T); pub trait L {} impl<T: L> W<T> { fn f(&self) {} } impl W<u32> { fn f(&self) {} }",
        ),
        (
            "neg_where_local",
            "pub trait Foo {} pub trait L {} impl<T> Foo for T where T: L {} impl Foo for u32 {}",
        ),
        (
            "up_disjoint",
            "use core::Conv; pub struct L; pub struct M; impl Conv<M> for L {}",
        ),
    ] {
        check_app(tag, src).unwrap_or_else(|e| panic!("{tag}: {e}"));
    }
}
