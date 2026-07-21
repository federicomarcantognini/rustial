1) Add a first-class marker/glyph overlay primitive, separate from InstancedBars.
Nodes, agents, POIs, handles, and edit anchors are not really “bars”. A MapMarkerInstance API could support local-up alignment, hybrid meter/pixel sizing, stable screen visibility, and optional depth behavior.

2) Finish true opaque routing for instanced bars.
The current bars renderer has phase selection in the API, but all slabs route through Transparent3d. That can be okay, but for fully opaque overlays it leaves ordering dependent on slab-level sorting. Proper opaque phase support would make overlays more deterministic.

3) Add depth policy options for overlays.
Something like DepthTest, DepthTestWithBias, and AlwaysOnTop would let rustapp choose whether nodes should be physically occluded by terrain/buildings or always readable as editing handles.

4) Add debug validation for instance slabs.
Rustial could warn on zero/invalid sizes, bad up/along, non-finite positions, empty extracted slabs, or “queued but not drawn” situations. The current diagnostic for missing mesh attachment is good; more render-path counters would help.

5) Provide map-aware marker builders.
A helper that takes GeoCoord, local-up policy, elevation, clearance, and size mode would reduce app-side mistakes around scene-origin-relative coordinates.