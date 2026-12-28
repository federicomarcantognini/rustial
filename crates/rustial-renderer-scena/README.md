# rustial-renderer-scena

[Scena](https://github.com/johannesPettersson80/scena) scene-graph renderer for Rustial.

This crate bridges retained frame output from `rustial-engine` into scena's
`Scene` / `Assets` / `Renderer` prepare-render lifecycle so host applications
can use Rustial through a scena-native backend path.

Most applications should depend on the [`rustial`](https://crates.io/crates/rustial) facade crate with its
`scena-renderer` feature instead.
