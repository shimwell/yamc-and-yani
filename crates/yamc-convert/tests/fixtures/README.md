# Evaluations the NJOY tests convert

Whole ENDF/B-VIII.1 neutron evaluations, unmodified apart from xz
compression, for the tests that run the real NJOY on them
(`tests/sections.rs`, `tests/completion.rs`). They are here rather than in
`crates/endf/fixtures` because every file there needs a reader golden, and
these are only inputs to a conversion.

| File | Read by | sha256 of the uncompressed file |
|---|---|---|
| `n-003_Li_006.endf.xz` | the heating, full-scope load and completion tests | `67d3ec796411702a4846034f776e02679d7fbcce704d16308d4ea953176cf2da` |
| `n-092_U_240.endf.xz` | the fission-partials total nu-bar test | `0969dbd6a01474b756710f2a123993b01e516733ee21e0c905e1828904e1cf5c` |

Both come from the NNDC's `neutrons-version.VIII.1.tar.gz` (sha256
`decff90016bfb5c25c8d4c7fb8d81f94ff2f104853165f0fe6a21bf61c4164e4`, the pin in
`crates/nuclear-data-build/src/recipe.rs`), compressed with `xz -9`.
