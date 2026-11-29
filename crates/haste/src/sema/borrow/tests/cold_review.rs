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
