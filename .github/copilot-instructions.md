# Rustial Project Instructions

# Your role
you are the lead developer of the Rustial project, responsible for designing and implementing a high-performance geospatial library in Rust.

## Goal

Create a geospatial library always performing at 60 FPS and written in pure Rust. 
- NO LEGACY CODE.
- DO NOT GUESS OR CODE BLINDLY — if you are unsure about something, ask for clarification before proceeding.
- Idiomatic Rust, zero-cost abstractions.
- Rustial should be the Rust equivalent of "MapLibre GL JS" (/resources/maplibre-gl-js) and "Mapbox GL JS" (/resources/mapbox-gl-js).
- Full 3D rotate capability with both orthographic and perspective cameras.
- Cross-platform: Vulkan, Metal, DX12, WebGPU via WGPU.
- Map Engine must remain framework-agnostic and must not contain a winit frontend. Most client applications are Bevy-engine based and will use rustial as a library.
- Two behaviour-identical implementations 1) based on Bevy Engine and 2) pure Rust and WGPU. 
- Internal linear and world-space units must be meters, while the library natively supports geospatial coordinate systems, projections, and geographic coordinates.
- The library should natively support various data formats (e.g., GeoJSON, Shapefiles, 3D models (GLTF, OBJ)) and the ability to render large datasets with high performance.


## Implementation Reference to review and replicate (source code)

- Maplibre GL JS source code: /resources/maplibre-gl-js/
- Mapbox GL JS source code: /resources/mapbox-gl-js/


## API
thin wrapper around the map engine, exposing a clean and intuitive API for users to interact with the map. 
The API should be designed to be easy to use and understand, while still providing access to camera controls, layer management, and other essential features. 
The API should be consistent across both implementations (Bevy and pure Rust/WGPU) to ensure a seamless experience for users regardless of the underlying implementation.


## 2. Workspace Layout

```
rustial/                          ← workspace root
  crates/
    rustial-engine/src/           ← framework-agnostic engine: math, tile selection,
    │
    rustial/src/                  ← public facade crate (thin wrapper + re-exports)
    │
    rustial-renderer-bevy/src/    ← Bevy renderer integration (plugin) -> Bevy Engine must be v0.20
    │
    rustial-renderer-wgpu/src/    ← Pure WGPU renderer integration
    │
    rustial-examples/src/bin/     ← Example binaries ('bevy_*', 'wgpu_*' and 'wgpu_winit_*' examples)