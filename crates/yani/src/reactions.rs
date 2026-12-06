//! Chain reaction type names and their ENDF MT numbers.
//!
//! The one resolver of these names, built from `endf::transmutation_reactions`, the table the
//! chain builder names its reactions from. It lives in `yani` rather than
//! in `yani-transmute` because the names are the chain file's own vocabulary,
//! produced by the chain reader in this crate, and because more than one
//! consumer needs to resolve them: the transmutation driver in `yani-transmute`
//! and N1S decay photon production in `yamc-physics`.
//!
//! Keeping a second copy is how `(n,2nd)` came to be mapped to MT 35
//! ((n,nd2a)) in the N1S path while every other copy in the workspace, and the
//! `endf` chain builder that wrote the names, said MT 11.

use std::collections::HashMap;
use std::sync::OnceLock;

/// Every name a chain reaction of `projectile` goes by, with the MT whose
/// cross section it folds.
///
/// Read from [`endf::transmutation_reactions`], the table the chain builder names its
/// reactions from, each name taking the first of its MTs, so the writer's
/// vocabulary and this one cannot drift apart. Two kinds the builder writes
/// that are not in that table are added: fission, and MT=5's "anything". A
/// neutron chain spells fission `fission` (all 88 fission rows of the
/// ENDF/B-VIII.1 reactions table), with `(n,fission)` accepted as an alias; a
/// proton's is `(p,fission)`.
///
/// The first name given for an MT is its canonical one, since
/// [`mt_to_reaction_type`] returns it and its result is used as a rate key
/// that has to match the chain's own reaction kind; `fission` is listed
/// before `(n,fission)` for that reason.
pub fn reaction_mt_pairs(
    projectile: endf::Projectile,
) -> impl Iterator<Item = (&'static str, i32)> {
    let fission: &[(&str, i32)] = if projectile == endf::NEUTRON {
        &[("fission", 18), ("(n,fission)", 18)]
    } else if projectile == endf::PROTON {
        &[("(p,fission)", 18)]
    } else {
        &[]
    };
    fission
        .iter()
        .copied()
        .chain(
            endf::transmutation_reactions(projectile)
                .iter()
                .map(|r| (r.name, r.mts[0])),
        )
        .chain(std::iter::once((projectile.anything, MT_ANYTHING)))
}

pub use endf::chain::ANYTHING;

/// MT=5, "anything": the reaction whose products MF=6 lists.
pub const MT_ANYTHING: i32 = 5;

/// The projectile whose reaction `kind` is (see
/// [`endf::Projectile::of_reaction`]).
pub fn projectile_of(kind: &str) -> Option<endf::Projectile> {
    endf::Projectile::of_reaction(kind)
}

/// The names of the subsections that hold a projectile's reactions and the
/// isomeric branching of them, in that order (see
/// [`nuclear_data_schema::projectile_subsections`]).
pub fn subsection_names(projectile: endf::Projectile) -> (&'static str, &'static str) {
    nuclear_data_schema::projectile_subsections(projectile.symbol)
}

/// Whether `kind` is a projectile's MT=5 "anything": `(n,X)` or `(p,X)`.
pub fn is_anything(kind: &str) -> bool {
    endf::PROJECTILES.iter().any(|p| p.anything == kind)
}

/// Whether `kind` is a projectile's own inelastic scattering, `(n,n')` or
/// `(p,p')`: the reaction that leaves its target the nuclide it was, in its
/// ground state or an isomer.
pub fn is_inelastic(kind: &str) -> bool {
    endf::PROJECTILES.iter().any(|p| p.inelastic == kind)
}

/// The MT of the inelastic scattering `kind` names, the total its isomer
/// partials are shares of: 4 for `(n,n')`, 103 for `(p,p')`. `None` for any
/// other kind.
pub fn inelastic_mt(kind: &str) -> Option<i32> {
    endf::PROJECTILES
        .iter()
        .find(|p| p.inelastic == kind)
        .map(|p| p.inelastic_mt())
}

/// Whether `kind` is a fission reaction, of any projectile.
pub fn is_fission(kind: &str) -> bool {
    kind.contains("fission")
}

/// The two lookups over [`reaction_mt_pairs`], indexed once per process.
///
/// Both used to be a linear `find` over 86 string literals. That is nothing on
/// its own, but `activation_mts` resolves every reaction kind of every one of a
/// chain's ~3820 nuclides on every `Material::transmute` call, which came to
/// roughly 5e6 string comparisons -- 40-60 ms per call, before any nuclear data
/// was read.
///
/// A name opens with its projectile, so every projectile's names share the one
/// name lookup. The MT lookup is the neutron's alone: an MT is another
/// reaction to another projectile, and the callers that go from an MT to a
/// name are tallies of a neutron transport.
///
/// Built with `or_insert`, so the MT lookup keeps the FIRST name listed for an
/// MT, which is what `find` returned and what the table's own doc comment
/// promises: that name is used as a rate key and has to match the chain's
/// spelling, so "fission" must win over the "(n,fission)" alias below it.
struct Index {
    by_name: HashMap<&'static str, i32>,
    by_mt: HashMap<i32, &'static str>,
}

fn index() -> &'static Index {
    static INDEX: OnceLock<Index> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut by_name = HashMap::new();
        let mut by_mt = HashMap::new();
        for projectile in endf::PROJECTILES {
            for (name, mt) in reaction_mt_pairs(projectile) {
                by_name.entry(name).or_insert(mt);
                if projectile == endf::NEUTRON {
                    by_mt.entry(mt).or_insert(name);
                }
            }
        }
        Index { by_name, by_mt }
    })
}

/// Get the MT number for a chain reaction type name, of any projectile.
pub fn reaction_type_to_mt(reaction_type: &str) -> Option<i32> {
    index().by_name.get(reaction_type).copied()
}

/// Get the neutron chain reaction type name for an MT number.
pub fn mt_to_reaction_type(mt: i32) -> Option<&'static str> {
    index().by_mt.get(&mt).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(n,2nd)` is MT 11 and `(n,nd2a)` is MT 35. These two were swapped in the
    /// N1S copy of this table, so N1S decay photon production looked up the
    /// wrong channel's cross section for every `(n,2nd)` chain reaction.
    #[test]
    fn two_neutron_deuteron_is_mt_11_not_35() {
        assert_eq!(reaction_type_to_mt("(n,2nd)"), Some(11));
        assert_eq!(reaction_type_to_mt("(n,nd2a)"), Some(35));
        assert_eq!(mt_to_reaction_type(11), Some("(n,2nd)"));
        assert_eq!(mt_to_reaction_type(35), Some("(n,nd2a)"));
    }

    /// No MT may be claimed by two different canonical names, and no name may
    /// appear twice. Aliases are allowed (several names may share one MT, as
    /// `fission` and `(n,fission)` do), but a repeated *name* would make
    /// `reaction_type_to_mt` depend on table order.
    #[test]
    fn names_are_unique() {
        let mut names: Vec<&str> = endf::PROJECTILES
            .into_iter()
            .flat_map(reaction_mt_pairs)
            .map(|(n, _)| n)
            .collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(before, names.len(), "a reaction name appears twice");
    }

    /// The first name listed for an MT is the canonical one. MT 18 is the only
    /// MT with an alias, and the chain files spell it `fission`, so a rate key
    /// of `(n,fission)` would match no chain reaction and silently remove
    /// fission from the network. `find` gave first-wins for free; the index
    /// behind these lookups has to be built to preserve it.
    #[test]
    fn the_first_name_listed_for_an_mt_wins() {
        assert_eq!(mt_to_reaction_type(18), Some("fission"));
        assert_eq!(reaction_type_to_mt("fission"), Some(18));
        assert_eq!(reaction_type_to_mt("(n,fission)"), Some(18));
    }

    /// Every entry must round trip through the canonical name for its MT, so
    /// that a rate key produced by `mt_to_reaction_type` always resolves back
    /// to the same MT. This is what makes the table safe to use in both
    /// directions.
    #[test]
    fn every_entry_round_trips() {
        for (name, mt) in reaction_mt_pairs(endf::NEUTRON) {
            let canonical = mt_to_reaction_type(mt).expect("MT resolves to a name");
            assert_eq!(
                reaction_type_to_mt(canonical),
                Some(mt),
                "{name} -> MT {mt} -> {canonical} did not return to MT {mt}"
            );
        }
    }

    /// An MT is another reaction to a proton: MT=4 is `(p,n)` where it is the
    /// neutron's inelastic scattering, and MT=103 the proton's own inelastic
    /// scattering where it is `(n,p)`.
    #[test]
    fn a_protons_names_resolve_to_its_own_mts() {
        assert_eq!(reaction_type_to_mt("(p,n)"), Some(4));
        assert_eq!(reaction_type_to_mt("(p,2n)"), Some(16));
        assert_eq!(reaction_type_to_mt("(p,gamma)"), Some(102));
        assert_eq!(reaction_type_to_mt("(p,a)"), Some(107));
        assert_eq!(reaction_type_to_mt("(p,X)"), Some(5));
        assert_eq!(reaction_type_to_mt("(p,fission)"), Some(18));
        // A proton leaving a proton's target is no transmutation.
        assert_eq!(reaction_type_to_mt("(p,p)"), None);
        assert_eq!(reaction_type_to_mt("(n,p)"), Some(103));
        // An MT read back is the neutron's name for it.
        assert_eq!(mt_to_reaction_type(4), None);
        assert_eq!(mt_to_reaction_type(103), Some("(n,p)"));
        assert_eq!(mt_to_reaction_type(16), Some("(n,2n)"));
    }

    #[test]
    fn a_kind_says_whose_reaction_it_is() {
        assert_eq!(projectile_of("(n,gamma)"), Some(endf::NEUTRON));
        assert_eq!(projectile_of("fission"), Some(endf::NEUTRON));
        assert_eq!(projectile_of("(p,2n)"), Some(endf::PROTON));
        assert_eq!(projectile_of("(p,fission)"), Some(endf::PROTON));
        assert_eq!(projectile_of("(d,n)"), None);
        assert_eq!(projectile_of("capture"), None);

        assert!(is_anything("(n,X)") && is_anything("(p,X)") && !is_anything("(p,n)"));
        assert!(is_inelastic("(n,n')") && is_inelastic("(p,p')") && !is_inelastic("(p,n)"));
        assert_eq!(inelastic_mt("(n,n')"), Some(4));
        assert_eq!(inelastic_mt("(p,p')"), Some(103));
        assert_eq!(inelastic_mt("(p,n)"), None);
        assert!(is_fission("fission") && is_fission("(p,fission)") && !is_fission("(p,n)"));
    }
}
