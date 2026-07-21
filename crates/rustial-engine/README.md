# rustial-engine

Framework-agnostic map engine for Rustial.

This crate contains the engine-side geospatial math, camera model, tile pipeline,
style/runtime orchestration, interaction state, and retained scene data shared by
all renderer backends.

See the workspace README for project-level usage and release notes.

## Frame-budget contract

`MapState` exposes a core-engine frame-budget policy through
`FrameBudgetConfig`. The default policy targets 60 FPS, records per-update wall
time, and bounds async data-task admission for terrain, vector tessellation,
per-tile vector buckets, and MVT decode work.

Hosts can tune the policy with `MapState::set_frame_budget_config`, then inspect
`MapState::frame_budget_diagnostics` or `FrameOutput::frame_budget` to detect
over-budget engine updates, admitted async work, deferred async work, and pending
task pressure by task family.

For pure-std hosts, `BoundedThreadDataTaskPool` provides a fixed-size worker
pool for terrain, vector, bucket, and decode tasks. Bevy or custom hosts can
still inject their own `DataTaskPool` implementation.