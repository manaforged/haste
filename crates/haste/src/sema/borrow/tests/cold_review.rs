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
