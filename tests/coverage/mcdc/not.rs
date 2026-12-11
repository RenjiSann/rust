#![feature(coverage_attribute)]
//@ edition: 2021
//@ compile-flags: -Zcoverage-options=mcdc
//@ llvm-cov-flags: --show-branches=count --show-mcdc

fn mcdc_not(a: bool, b: bool) {
    if a && !b {
        say("hi")
    }
}

fn mcdc_not_not(a: bool, b: bool) {
    if a && !!b {
        say("hi")
    }
}

fn mcdc_not_sub_expr(a: bool, b: bool, c: bool) {
    if a && !(b || c) {
        say("hi")
    }
}

fn mcdc_not_not_sub_expr(a: bool, b: bool, c: bool) {
    if a && !!(b || c) {
        say("hi")
    }
}

#[coverage(off)]
fn main() {
    mcdc_not(false, false);
    mcdc_not(true, false);

    mcdc_not_not(true, true);
    mcdc_not_not(false, true);

    mcdc_not_sub_expr(true, false, false);
    mcdc_not_sub_expr(true, false, true);

    mcdc_not_not_sub_expr(true, false, false);
    mcdc_not_not_sub_expr(true, false, true);
}

#[coverage(off)]
fn say(message: &str) {
    core::hint::black_box(message);
}
