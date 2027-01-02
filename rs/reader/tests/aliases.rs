//! The role of a parameter whose type is a `using` alias of the same file.
use aether_reader::signatures;

#[test]
fn an_alias_that_ends_in_its_own_name_is_a_plain_type_and_is_not_followed_forever() {
    let text =
        "using Real = aether::Real;\ninline void k(Real v, aether::Mutable<Real> y) { y = v; }\n";
    let found = signatures(text);
    assert_eq!(found[0].params[0].role, None);
    assert_eq!(found[0].params[1].role, Some("mutable"));
}

#[test]
fn an_alias_of_a_view_is_read_as_the_view_it_names_and_const_at_the_use_makes_it_a_read() {
    let text =
        "using Plane = View<double, extents<dyn>>;\ninline void k(const Plane a, Plane b) { }\n";
    let roles: Vec<_> = signatures(text)[0].params.iter().map(|p| p.role).collect();
    assert_eq!(roles, [Some("view_read"), Some("view_write")]);
}
