Remove-Item docs\debug\bevy_flyto.log -ErrorAction SilentlyContinue
$env:RUST_LOG = "warn,rustial_renderer_bevy::systems::performance=info"
cargo run --release -p rustial-examples --bin bevy_flyto 2> docs\debug\bevy_flyto.log
