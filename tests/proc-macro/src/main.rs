use pm_derive::{Total, doubled, literals, make_const, replace_impl, replace_struct};

#[derive(Total)]
struct Point {
    x: i64,
    y: i32,
    #[skip]
    z: u8,
}

#[doubled]
fn base(x: i64) -> i64 {
    x + 1
}

#[doubled(5)]
fn other(x: i64) -> i64 {
    x - 4
}

make_const!(SEVEN, 7);

pub fn case_derive_total(input: i64) -> i64 {
    let point = Point { x: input, y: 3, z: 9 };
    point.total() * 10 + Point::field_count() as i64
}

pub fn case_attr_doubled(input: i64) -> i64 {
    base_doubled(input) * 100 + other_doubled(input)
}

pub fn case_bang_const(input: i64) -> i64 {
    SEVEN + input + literals!()
}

#[replace_struct]
#[derive(Debug)]
struct Replaced {
    unused: usize,
}

#[replace_impl]
impl Replaced {
    pub fn val(self) -> i64 {
        self.unused as i64
    }
}

macro_rules! add_extra_method {
    ($name:ident, $mul:expr) => {
        pub fn $name(&self) -> i64 {
            self.0 * $mul
        }
    };
}

struct AfterReplaced(i64);

impl AfterReplaced {
    add_extra_method!(scaled, 7);
}

pub fn case_attr_consume_descendants(input: i64) -> i64 {
    let r = Replaced(input);
    let dbg_len = format!("{r:?}").len() as i64;
    let after = AfterReplaced(input);
    r.val() + dbg_len + after.scaled()
}

include!("../../case_inputs.rs");

fn main() {
    for input in CASE_INPUTS {
        println!("case_derive_total {input} {}", case_derive_total(input));
        println!("case_attr_doubled {input} {}", case_attr_doubled(input));
        println!("case_bang_const {input} {}", case_bang_const(input));
        println!(
            "case_attr_consume_descendants {input} {}",
            case_attr_consume_descendants(input)
        );
    }
}
