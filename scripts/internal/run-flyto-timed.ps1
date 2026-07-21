Remove-Item docs\debug\bevy_flyto.log -ErrorAction SilentlyContinue
$env:RUST_LOG = "warn,rustial_renderer_bevy::systems::performance=info"
# Auto-exit after 20 seconds so we can read the FPS samples.
$env:RUSTIAL_AUTOEXIT_SECONDS = "20"
cargo run --release -p rustial-examples --bin bevy_flyto 2> docs\debug\bevy_flyto.log
