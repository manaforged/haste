use super::soundness_p0::{
    MIN_CORE_TRAITS, find_app_item, load_borrow_fixture, run_borrow_on_item,
};
use crate::sema::substs::Substs;
use crate::sema::{Cache, Context};

#[test]
fn cold_review_soundness_fixes() {
    let app_src = concat!(
        "fn use_val<T>(_: T) {}\n",
        "struct Inner(u32);\n",
        "impl Copy for Inner {}\n",
        "impl Inner { fn consume(self) -> u32 { self.0 } }\n",
        "struct Guard<'a>(&'a mut u32);\n",
        "impl<'a> Drop for Guard<'a> { fn drop(&mut self) { *self.0 = 1; } }\n",
        "static INNER_VAL: Inner = Inner(7);\n",
        "impl<'a> core::ops::Deref for Guard<'a> {\n",
        "    type Target = Inner;\n",
        "    fn deref(&self) -> &Inner { &INNER_VAL }\n",
        "}\n",
        "fn bad_autoderef_by_val() -> u32 {\n",
        "    let mut x = 0u32;\n",
        "    let v = Guard(&mut x).consume();\n",
        "    use_val(x);\n",
        "    v\n",
        "}\n",
        "struct Weird<const N: usize, A, B: 'static>(A, B);\n",
        "fn need_static<T: 'static>() {}\n",
        "fn bad_const_generic_shift<A, B>(_w: &Weird<4, A, B>) {\n",
        "    need_static::<A>();\n",
        "}\n",
        "fn ok_const_generic_shift<A, B>(_w: &Weird<4, A, B>) {\n",
        "    need_static::<B>();\n",
        "}\n",
        "trait Iterator { type Item; }\n",
        "trait IntoIterator { type Item; }\n",
        "struct SliceIter<'a, T>(&'a [T]);\n",
        "impl<'a, T> Iterator for SliceIter<'a, T> { type Item = &'a T; }\n",
        "struct Copied<I>(I);\n",
        "impl<I> Iterator for Copied<I> { type Item = u32; }\n",
        "impl<I> IntoIterator for Copied<I> { type Item = u32; }\n",
        "impl<'a, T> SliceIter<'a, T> { fn copied(self) -> Copied<SliceIter<'a, T>> { Copied(self) } }\n",
        "struct MySlice<T>([T; 2]);\n",
        "impl<T> MySlice<T> { fn iter(&self) -> SliceIter<'_, T> { SliceIter(&self.0) } }\n",
        "struct MyVec<T>(core::marker::PhantomData<T>);\n",
        "impl<T> MyVec<T> {\n",
        "    fn new() -> Self { MyVec(core::marker::PhantomData) }\n",
        "    fn push(&mut self, _v: T) {}\n",
        "    fn extend<I: IntoIterator<Item = T>>(&mut self, _it: I) {}\n",
        "}\n",
        "fn bad_vec_push_copied() {\n",
        "    let r = MySlice([1u32, 2]);\n",
        "    let mut v = MyVec::new();\n",
        "    v.push(r.iter().copied());\n",
        "    use_val(r);\n",
        "    use_val(v);\n",
        "}\n",
        "fn ok_vec_extend_copied() {\n",
        "    let r = MySlice([1u32, 2]);\n",
        "    let mut v = MyVec::<u32>::new();\n",
        "    v.extend(r.iter().copied());\n",
        "    use_val(r);\n",
        "    use_val(v);\n",
        "}\n",
        "fn bad_ret_copied<'a, 'b>(r: &'a MySlice<u32>) -> Copied<SliceIter<'b, u32>> {\n",
        "    r.iter().copied()\n",
        "}\n",
        "fn bad_match_tuple<'a, 'b>(c: bool, x: &'a u32, y: &'b u32) -> (&'a u32, &'b u32) {\n",
        "    match c {\n",
        "        true => (y, x),\n",
        "        false => (x, y),\n",
        "    }\n",
        "}\n",
        "struct TwoLt<'a, 'b: 'static>(&'a u32, &'b u32);\n",
        "static ZERO: u32 = 0;\n",
        "fn make_two_lt<'a>(x: &'a u32) -> TwoLt<'a, 'static> { TwoLt(x, &ZERO) }\n",
        "fn make_two_lt_both<'a, 'b: 'static>(x: &'a u32, y: &'b u32) -> TwoLt<'a, 'b> { TwoLt(x, y) }\n",
        "fn ok_two_lt<'a>(x: &'a u32) -> TwoLt<'a, 'static> {\n",
        "    make_two_lt(x)\n",
        "}\n",
        "const fn repeat_len() -> usize { 4 }\n",
        "fn ok_repeat_const_call() -> [u8; repeat_len()] { [0u8; repeat_len()] }\n",
        "fn bad_two_lt<'a, 'b>(x: &'a u32, y: &'b u32) -> TwoLt<'a, 'b> {\n",
        "    make_two_lt_both(x, y)\n",
        "}\n",
    );
    let core_src = format!(
        "{MIN_CORE_TRAITS}\n{}",
        concat!(
            "pub mod marker { pub struct PhantomData<T: ?Sized>; }\n",
            "pub mod ops { #[lang = \"deref\"] pub trait Deref { type Target: ?Sized; fn deref(&self) -> &Self::Target; } }\n",
        ),
    );
    let (dir, outline, names) =
        load_borrow_fixture("cold_review_fixes", "2021", &core_src, app_src);
    let mut cx = Context::new(&outline, &names, Cache::default());
    let e1 = run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "bad_autoderef_by_val"),
        Substs::EMPTY,
    )
    .expect_err("auto-deref by-value method receiver must not skip drop-temp check");
    assert!(e1.to_string().contains("error[borrow]"), "got: {e1}");
    let a_param = cx.types.intern(crate::sema::ty::Kind::Param(0));
    let b_param = cx.types.intern(crate::sema::ty::Kind::Param(1));
    let ab_substs = cx.types.intern_substs(&[a_param, b_param]);
    let e2 = run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "bad_const_generic_shift"),
        ab_substs,
    )
    .expect_err("const generic arg must not shift type-param index to falsely mark A: 'static");
    assert!(e2.to_string().contains("error[borrow]"), "got: {e2}");
    run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "ok_const_generic_shift"),
        ab_substs,
    )
    .expect("B: 'static after const generic N must still be recognized");
    let e3a = run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "bad_vec_push_copied"),
        Substs::EMPTY,
    )
    .expect_err("vec.push(r.iter().copied()) must retain borrow on r");
    assert!(e3a.to_string().contains("error[borrow]"), "got: {e3a}");
    run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "ok_vec_extend_copied"),
        Substs::EMPTY,
    )
    .expect("vec.extend(r.iter().copied()) must release borrow on r");
    let e3b = run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "bad_ret_copied"),
        Substs::EMPTY,
    )
    .expect_err("returning r.iter().copied() with mismatched lifetime must be rejected");
    assert!(e3b.to_string().contains("error[borrow]"), "got: {e3b}");
    let e4 = run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "bad_match_tuple"),
        Substs::EMPTY,
    )
    .expect_err("match returning swapped tuple lifetimes must be rejected");
    assert!(e4.to_string().contains("error[borrow]"), "got: {e4}");
    run_borrow_on_item(&mut cx, find_app_item(&outline, "ok_two_lt"), Substs::EMPTY)
        .expect("TwoLt<'a, 'static> must not demand x: 'static");
    let e5 = run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "bad_two_lt"),
        Substs::EMPTY,
    )
    .expect_err("TwoLt<'a, 'b: 'static> must demand y: 'static");
    assert!(e5.to_string().contains("error[borrow]"), "got: {e5}");
    run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "ok_repeat_const_call"),
        Substs::EMPTY,
    )
    .expect("const call in array repeat count must not panic on Ty::NONE");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn base_db_unlock_regressions() {
    let app_src = concat!(
        "mod inner { pub trait Base: 'static {} pub trait Db: Base {} }\n",
        "fn need_static<T: ?Sized + 'static>(_: &T) {}\n",
        "pub struct Handle;\n",
        "const _: () = {\n",
        "    use inner as zalsa;\n",
        "    impl Handle {\n",
        "        pub fn use_db<D: ?Sized + zalsa::Db>(db: &D) { need_static(db); }\n",
        "    }\n",
        "};\n",
        "pub trait Marker {}\n",
        "pub struct Dispatch<T>(core::marker::PhantomData<T>);\n",
        "impl<T: Marker> Dispatch<T> { pub fn check() {} }\n",
        "pub trait Fallback<T> { fn check(); }\n",
        "impl<T: 'static> Fallback<T> for Dispatch<T> { fn check() {} }\n",
        "pub fn ok_inherent_trait_fallback() { Dispatch::<u32>::check(); }\n",
        "pub struct Entry<'a, V>(&'a mut V);\n",
        "impl<'a, V> Entry<'a, V> { pub fn into_mut(self) -> &'a mut V { self.0 } }\n",
        "pub trait MapLike<V> { type E<'a> where Self: 'a; fn take<'a>(e: Self::E<'a>) -> &'a mut V where Self: 'a; }\n",
        "pub struct Holder<K, V>(core::marker::PhantomData<(K, V)>);\n",
        "impl<K, V> MapLike<V> for Holder<K, V> {\n",
        "    type E<'a> = Entry<'a, V> where Self: 'a;\n",
        "    fn take<'a>(e: Self::E<'a>) -> &'a mut V where Self: 'a { e.into_mut() }\n",
        "}\n",
        "pub struct MyBox<T>(T);\n",
        "impl<T> core::ops::Deref for MyBox<T> { type Target = T; fn deref(&self) -> &T { &self.0 } }\n",
        "impl<T> core::ops::DerefMut for MyBox<T> { fn deref_mut(&mut self) -> &mut T { &mut self.0 } }\n",
        "pub struct Outer<'a, V>(Entry<'a, MyBox<V>>);\n",
        "pub struct Val(u32);\n",
        "impl Val { pub fn as_mut_u32(&mut self) -> &mut u32 { &mut self.0 } }\n",
        "impl<'a> Outer<'a, Val> {\n",
        "    pub fn ok_deref_call_mut(self) -> &'a mut u32 { self.0.into_mut().as_mut_u32() }\n",
        "}\n",
        "pub enum Action<'b> { Keep, Replace(&'b u32) }\n",
        "pub struct Buf(u32);\n",
        "impl Buf { pub fn get(&self) -> &u32 { &self.0 } pub fn set(&mut self, v: u32) { self.0 = v; } }\n",
        "pub fn ok_hrtb_outer_ret<'b>(v: &mut Buf, cb: &mut dyn core::ops::FnMut(&u32) -> Action<'b>) {\n",
        "    let cur = v.get();\n",
        "    match cb(cur) {\n",
        "        Action::Keep => { let _ = *cur; }\n",
        "        Action::Replace(s) => { let _ = *cur; v.set(*s); }\n",
        "    }\n",
        "}\n",
        "pub trait Cfg { type View: ?Sized; }\n",
        "pub struct CfgImpl;\n",
        "impl Cfg for CfgImpl { type View = dyn inner::Db; }\n",
        "pub struct Ing<C: Cfg>(core::cell::UnsafeCell<u32>, core::marker::PhantomData<C>);\n",
        "impl<C: Cfg> Ing<C> {\n",
        "    pub fn fetch<'db>(&'db self, _db: &'db C::View) -> &'db u32 { loop {} }\n",
        "}\n",
        "pub fn ok_method_local_lt<'db>(ing: &'db Ing<CfgImpl>, db: &'db dyn inner::Db) -> &'db u32 {\n",
        "    ing.fetch(db)\n",
        "}\n",
        "pub struct Slot<'a>(core::cell::UnsafeCell<&'a u32>);\n",
        "impl<'a> Slot<'a> { pub fn put<'db: 'a>(&'db self, _x: &'db u32) {} }\n",
        "pub fn bad_method_local_outlives<'a>(slot: &'a Slot<'a>) {\n",
        "    let local = 1u32;\n",
        "    slot.put(&local);\n",
        "}\n",
        "pub trait Tag<'a>: 'static {}\n",
        "pub struct Wrap<T: ?Sized>(core::marker::PhantomData<T>);\n",
        "pub fn make_tag<'a>(_x: &'a u32) -> Wrap<dyn Tag<'a>> { Wrap(core::marker::PhantomData) }\n",
        "pub fn bad_static_trait_with_lt<'a>() -> Wrap<dyn Tag<'a>> {\n",
        "    let local = 1u32;\n",
        "    make_tag(&local)\n",
        "}\n",
    );
    let core_src = format!(
        "{MIN_CORE_TRAITS}\n{}",
        concat!(
            "pub mod marker { pub struct PhantomData<T: ?Sized>; }\n",
            "pub mod cell { #[lang = \"unsafe_cell\"] pub struct UnsafeCell<T: ?Sized>(T); }\n",
            "pub mod ops {\n",
            "    #[lang = \"deref\"] pub trait Deref { type Target: ?Sized; fn deref(&self) -> &Self::Target; }\n",
            "    #[lang = \"deref_mut\"] pub trait DerefMut: Deref { fn deref_mut(&mut self) -> &mut Self::Target; }\n",
            "    #[lang = \"fn_once\"] pub trait FnOnce<Args> { type Output; fn call_once(self, args: Args) -> Self::Output; }\n",
            "    #[lang = \"fn_mut\"] pub trait FnMut<Args>: FnOnce<Args> { fn call_mut(&mut self, args: Args) -> Self::Output; }\n",
            "}\n",
        ),
    );
    let (dir, outline, names) =
        load_borrow_fixture("basedb_unlock_reg", "2021", &core_src, app_src);
    let mut cx = Context::new(&outline, &names, Cache::default());
    run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "ok_inherent_trait_fallback"),
        Substs::EMPTY,
    )
    .expect("unsatisfied inherent impl bound must fall back to trait impl in scope");
    let k_p = cx.types.intern(crate::sema::ty::Kind::Param(0));
    let v_p = cx.types.intern(crate::sema::ty::Kind::Param(1));
    let kv = cx.types.intern_substs(&[k_p, v_p]);
    let take_item = {
        let app = outline.crates.len() - 1;
        outline.crates[app]
            .files
            .iter()
            .enumerate()
            .find_map(|(f, file)| {
                file.items.items.iter().enumerate().find_map(|(i, item)| {
                    (item.body.is_some()
                        && item.name.is_some_and(|n| file.source.text(n) == "take"))
                    .then_some(crate::names::ItemRef {
                        krate: app as u32,
                        file: f as u32,
                        item: i as u32,
                    })
                })
            })
            .expect("impl take item")
    };
    run_borrow_on_item(&mut cx, take_item, kv)
        .expect("where Self: 'a must satisfy return lifetime 'a for GAT param");
    run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "ok_deref_call_mut"),
        Substs::EMPTY,
    )
    .expect("auto-deref mut method on &mut Box<T> call result must not flag temp");
    run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "ok_hrtb_outer_ret"),
        Substs::EMPTY,
    )
    .expect("impl FnMut(&T) -> Action<'b> must not tie input borrow to outer 'b");
    run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "ok_method_local_lt"),
        Substs::EMPTY,
    )
    .expect("method-local lifetime &'db C::View must not tie into interior-mutable self");
    let e_put = run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "bad_method_local_outlives"),
        Substs::EMPTY,
    )
    .expect_err("inline <'db: 'a> bound on method-local lifetime must not bypass self tie");
    assert!(e_put.to_string().contains("error[borrow]"), "got: {e_put}");
    let e_tag = run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "bad_static_trait_with_lt"),
        Substs::EMPTY,
    )
    .expect_err("dyn Tag<'a> with 'static supertrait must still hold borrow for 'a");
    assert!(e_tag.to_string().contains("error[borrow]"), "got: {e_tag}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn zip_map_collect_peels_borrow_free_side_and_rejects_escape() {
    let core_src = format!(
        "{MIN_CORE_TRAITS}\n{}",
        concat!(
            "#[lang = \"copy\"] pub trait Copy {}\n",
            "impl Copy for u32 {}\n",
            "impl Copy for usize {}\n",
            "impl<T: ?Sized> Copy for &T {}\n",
            "pub mod marker { pub struct PhantomData<T: ?Sized>; }\n",
            "pub mod ops {\n",
            "    #[lang = \"fn_once\"] pub trait FnOnce<Args> { type Output; fn call_once(self, args: Args) -> Self::Output; }\n",
            "    #[lang = \"fn_mut\"] pub trait FnMut<Args>: FnOnce<Args> { fn call_mut(&mut self, args: Args) -> Self::Output; }\n",
            "}\n",
            "pub mod iter {\n",
            "    pub trait IntoIterator { type Item; type IntoIter: Iterator<Item = Self::Item>; fn into_iter(self) -> Self::IntoIter; }\n",
            "    pub trait FromIterator<A> { fn from_iter<T: IntoIterator<Item = A>>(iter: T) -> Self; }\n",
            "    pub struct Zip<A, B>(A, B);\n",
            "    pub struct Map<I, F>(I, F);\n",
            "    pub trait Iterator {\n",
            "        type Item;\n",
            "        fn zip<U: IntoIterator>(self, other: U) -> Zip<Self, U::IntoIter> where Self: crate::Sized { loop {} }\n",
            "        fn map<B, F: crate::ops::FnMut<(Self::Item,), Output = B>>(self, f: F) -> Map<Self, F> where Self: crate::Sized { loop {} }\n",
            "        fn collect<B: FromIterator<Self::Item>>(self) -> B where Self: crate::Sized { loop {} }\n",
            "    }\n",
            "    impl<I: Iterator> IntoIterator for I { type Item = I::Item; type IntoIter = I; fn into_iter(self) -> I { self } }\n",
            "    impl<A: Iterator, B: Iterator> Iterator for Zip<A, B> { type Item = (A::Item, B::Item); }\n",
            "    impl<I: Iterator, B, F: crate::ops::FnMut<(I::Item,), Output = B>> Iterator for Map<I, F> { type Item = B; }\n",
            "}\n",
            "pub struct SliceIter<'a, T>(&'a [T]);\n",
            "impl<'a, T> iter::Iterator for SliceIter<'a, T> { type Item = &'a T; }\n",
            "impl<'a, T> iter::IntoIterator for &'a [T] { type Item = &'a T; type IntoIter = SliceIter<'a, T>; fn into_iter(self) -> SliceIter<'a, T> { SliceIter(self) } }\n",
            "pub struct Vec<T>(marker::PhantomData<T>);\n",
            "impl<T> Vec<T> {\n",
            "    pub fn new() -> Self { Vec(marker::PhantomData) }\n",
            "    pub fn push(&mut self, _v: T) {}\n",
            "    pub fn split_first(&self) -> (&T, &[T]) { loop {} }\n",
            "    pub fn iter(&self) -> SliceIter<'_, T> { loop {} }\n",
            "    pub fn iter_mut(&mut self) {}\n",
            "}\n",
            "impl<'a, T> iter::IntoIterator for &'a Vec<T> { type Item = &'a T; type IntoIter = SliceIter<'a, T>; fn into_iter(self) -> SliceIter<'a, T> { loop {} } }\n",
            "impl<T> iter::FromIterator<T> for Vec<T> { fn from_iter<I: iter::IntoIterator<Item = T>>(_: I) -> Self { loop {} } }\n",
        ),
    );
    let app_src = concat!(
        "use core::iter::Iterator;\n",
        "use core::{SliceIter, Vec};\n",
        "fn use_val<T>(_: T) {}\n",
        "fn slice_iter<'a, T>(s: &'a [T]) -> SliceIter<'a, T> { loop {} }\n",
        "struct Cmd<'a>(&'a u32, Vec<(&'a u32, u32)>);\n",
        "fn ok_zip_map_collect_peels_slice_indices<'a>(expr: &'a u32, items: &[(&'a u32, u32)]) -> Vec<Cmd<'a>> {\n",
        "    let mut cmds: Vec<Cmd<'a>> = Vec::new();\n",
        "    let mut index: Vec<u32> = Vec::new();\n",
        "    let (_first, rest) = index.split_first();\n",
        "    let params: Vec<(&'a u32, u32)> = slice_iter(items)\n",
        "        .zip(rest)\n",
        "        .map(|((n, _v), i)| (*n, *i))\n",
        "        .collect();\n",
        "    cmds.push(Cmd(expr, params));\n",
        "    index.iter_mut();\n",
        "    cmds\n",
        "}\n",
        "fn bad_zip_map_collect_returns_zipped_ref<'a>(items: &[(&'a u32, u32)]) {\n",
        "    let mut index: Vec<u32> = Vec::new();\n",
        "    let (_first, rest) = index.split_first();\n",
        "    let out: Vec<&u32> = slice_iter(items).zip(rest).map(|(_, i)| i).collect();\n",
        "    index.iter_mut();\n",
        "    use_val(out);\n",
        "}\n",
        "fn bad_zip_map_uncollected_keeps_borrow<'a>(items: &[(&'a u32, u32)]) {\n",
        "    let mut index: Vec<u32> = Vec::new();\n",
        "    let (_first, rest) = index.split_first();\n",
        "    let it = slice_iter(items).zip(rest).map(|((n, _), _)| *n);\n",
        "    index.iter_mut();\n",
        "    use_val(it);\n",
        "}\n",
        "fn bad_zip_map_collect_temp_array_ref() {\n",
        "    let mut s = 1u32;\n",
        "    let index: Vec<u32> = Vec::new();\n",
        "    let out: Vec<&u32> = slice_iter(&[&s]).zip(&index).map(|(a, _)| *a).collect();\n",
        "    s = 2;\n",
        "    use_val(out);\n",
        "}\n",
    );
    let (dir, outline, names) =
        load_borrow_fixture("zip_map_collect_peel", "2021", &core_src, app_src);
    let mut cx = Context::new(&outline, &names, Cache::default());
    run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "ok_zip_map_collect_peels_slice_indices"),
        Substs::EMPTY,
    )
    .expect("zip+map+collect peeling borrow-free slice refs must release index borrow");
    for bad in [
        "bad_zip_map_collect_returns_zipped_ref",
        "bad_zip_map_uncollected_keeps_borrow",
        "bad_zip_map_collect_temp_array_ref",
    ] {
        let err = run_borrow_on_item(&mut cx, find_app_item(&outline, bad), Substs::EMPTY)
            .expect_err(bad);
        assert!(err.to_string().contains("error[borrow]"), "{bad}: {err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

const MINI_CORE: &str = concat!(
    "pub mod marker {\n",
    "    #[lang = \"sized\"] pub trait Sized {}\n",
    "    #[lang = \"copy\"] pub trait Copy {}\n",
    "    #[lang = \"send\"] pub unsafe auto trait Send {}\n",
    "}\n",
    "#[lang = \"drop\"] pub trait Drop { fn drop(&mut self); }\n",
);

fn find_impl_method_with_body(
    outline: &crate::outline::Outline,
    name: &str,
) -> crate::names::ItemRef {
    let file = &outline.crates[1].files[0];
    file.items
        .items
        .iter()
        .enumerate()
        .find_map(|(i, it)| {
            (it.body.is_some() && it.name.is_some_and(|n| file.source.text(n) == name)).then_some(
                crate::names::ItemRef {
                    krate: 1,
                    file: 0,
                    item: i as u32,
                },
            )
        })
        .unwrap_or_else(|| panic!("no item with body named {name}"))
}

#[test]
fn self_borrowing_mut_arg_loop_rejected_single_call_accepted() {
    let app_src = concat!(
        "fn take_self_ref<'a>(x: &'a mut [&'a mut u32]) {}\n",
        "fn bad_loop() {\n",
        "    let mut v = 0u32;\n",
        "    let mut a = [&mut v];\n",
        "    loop {\n",
        "        take_self_ref(&mut a);\n",
        "    }\n",
        "}\n",
        "fn ok_single() {\n",
        "    let mut v = 0u32;\n",
        "    let mut a = [&mut v];\n",
        "    take_self_ref(&mut a);\n",
        "}\n",
    );
    let (dir, outline, names) = load_borrow_fixture("self_borrow_loop", "2021", MINI_CORE, app_src);
    let mut cx = Context::new(&outline, &names, Cache::default());
    run_borrow_on_item(&mut cx, find_app_item(&outline, "ok_single"), Substs::EMPTY)
        .expect("single call to self-borrowing mut ref without later use must pass");
    let err = run_borrow_on_item(&mut cx, find_app_item(&outline, "bad_loop"), Substs::EMPTY)
        .expect_err("looping call to self-borrowing mut ref must fail");
    assert!(err.to_string().contains("error[borrow]"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mut_deref_coercion_through_shared_ref_is_borrow_error() {
    let app_src = concat!(
        "struct X<T>(T);\n",
        "struct Y;\n",
        "fn bar<T>(_: &mut X<T>) {}\n",
        "fn id<T>(_: &mut T) {}\n",
        "fn bad_mut_deref() {\n",
        "    let x = X(Y);\n",
        "    let mut xm = &x;\n",
        "    bar(&mut xm);\n",
        "}\n",
        "fn ok_generic_ref() {\n",
        "    let x = X(Y);\n",
        "    let mut xm = &x;\n",
        "    id(&mut xm);\n",
        "}\n",
    );
    let (dir, outline, names) = load_borrow_fixture("mut_deref_shared", "2021", MINI_CORE, app_src);
    let mut cx = Context::new(&outline, &names, Cache::default());
    run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "ok_generic_ref"),
        Substs::EMPTY,
    )
    .expect("generic &mut T should accept &mut &X without derefing");
    let err = run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "bad_mut_deref"),
        Substs::EMPTY,
    )
    .expect_err("mut deref coercion through & must fail");
    assert!(err.to_string().contains("error[borrow]"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn trait_impl_early_bound_lifetime_mismatch_and_body_borrow() {
    let app_src = concat!(
        "struct Inv<'a>(&'a mut &'a isize);\n",
        "trait Foo<'a> {\n",
        "    fn no_bound<'b>(self, b: Inv<'b>);\n",
        "    fn okay_bound<'b, 'c: 'a + 'b>(self, b: Inv<'b>, c: Inv<'c>);\n",
        "}\n",
        "struct S;\n",
        "impl<'a> Foo<'a> for S {\n",
        "    fn no_bound<'b: 'a>(self, _b: Inv<'b>) {}\n",
        "    fn okay_bound<'b, 'c: 'b>(self, _b: Inv<'b>, _c: Inv<'c>) {}\n",
        "}\n",
        "trait BadArity {\n",
        "    fn example(val: ());\n",
        "}\n",
        "struct T1(i32);\n",
        "impl BadArity for T1 {\n",
        "    fn example(&self, input: &i32) {\n",
        "        *input = self.0;\n",
        "    }\n",
        "}\n",
    );
    let (dir, outline, names) =
        load_borrow_fixture("trait_impl_lt_body", "2021", MINI_CORE, app_src);
    let mut cx = Context::new(&outline, &names, Cache::default());
    let lt_err = run_borrow_on_item(
        &mut cx,
        find_impl_method_with_body(&outline, "no_bound"),
        Substs::EMPTY,
    )
    .expect_err("early-bound lifetime mismatch in trait impl must fail");
    assert!(lt_err.to_string().contains("error[borrow]"), "{lt_err}");
    let body_err = run_borrow_on_item(
        &mut cx,
        find_impl_method_with_body(&outline, "example"),
        Substs::EMPTY,
    )
    .expect_err("body borrow error must still fire when impl arity mismatches trait");
    assert!(body_err.to_string().contains("error[borrow]"), "{body_err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn edition_2021_rpit_auto_trait_uncaptured_lifetime_rejected() {
    let core_src = concat!(
        "pub mod marker {\n",
        "    #[lang = \"sized\"] pub trait Sized {}\n",
        "    #[lang = \"copy\"] pub trait Copy {}\n",
        "    #[lang = \"send\"] pub unsafe auto trait Send {}\n",
        "}\n",
        "#[lang = \"drop\"] pub trait Drop { fn drop(&mut self); }\n",
        "pub trait Future { type Output; }\n",
    );
    let app_src = concat!(
        "use core::Future;\n",
        "use core::marker::Send;\n",
        "struct Simple;\n",
        "impl Future for Simple { type Output = (); }\n",
        "trait Load<'a>: Sized {}\n",
        "impl<'a> Load<'a> for &'a u8 {}\n",
        "fn force_send<T: Send>(_: T) {}\n",
        "fn load<'a, T: Load<'a>>(_: T) -> impl Future { Simple }\n",
        "fn bad_send() {\n",
        "    let local = 0u8;\n",
        "    force_send(load(&local));\n",
        "}\n",
        "fn ok_no_send() {\n",
        "    let local = 0u8;\n",
        "    let _ = load(&local);\n",
        "}\n",
    );
    let (dir, outline, names) = load_borrow_fixture("rpit_auto_2021", "2021", core_src, app_src);
    let mut cx = Context::new(&outline, &names, Cache::default());
    run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "ok_no_send"),
        Substs::EMPTY,
    )
    .expect("without Send requirement, edition 2021 RPIT call must pass");
    let err = run_borrow_on_item(&mut cx, find_app_item(&outline, "bad_send"), Substs::EMPTY)
        .expect_err("Send on edition 2021 RPIT with uncaptured lifetime bound must fail");
    assert!(err.to_string().contains("error[borrow]"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ref_scalar_mul_propagates_int_type_to_borrow_check() {
    let core_src = concat!(
        "#[lang = \"drop\"] pub trait Drop { fn drop(&mut self); }\n",
        "#[lang = \"mul\"]\n",
        "pub trait Mul<Rhs = Self> {\n",
        "    type Output;\n",
        "    fn mul(self, rhs: Rhs) -> Self::Output;\n",
        "}\n",
        "impl Mul<&u32> for &u32 { type Output = u32; fn mul(self, rhs: &u32) -> u32 { *self * *rhs } }\n",
        "impl Mul<&u32> for u32 { type Output = u32; fn mul(self, rhs: &u32) -> u32 { self * *rhs } }\n",
    );
    let app_src = concat!(
        "fn bad_immut_assign() -> u32 {\n",
        "    let a = 0;\n",
        "    a = &0 * &1 * &2;\n",
        "    a\n",
        "}\n",
    );
    let (dir, outline, names) = load_borrow_fixture("ref_scalar_mul", "2021", core_src, app_src);
    let mut cx = Context::new(&outline, &names, Cache::default());
    let err = run_borrow_on_item(
        &mut cx,
        find_app_item(&outline, "bad_immut_assign"),
        Substs::EMPTY,
    )
    .expect_err("assigning ref-scalar mul to immutable u32 local must fail in borrowck");
    assert!(err.to_string().contains("error[borrow]"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}
