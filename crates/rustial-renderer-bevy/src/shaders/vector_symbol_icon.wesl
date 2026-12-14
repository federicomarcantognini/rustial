import bevy_pbr::render::{
    mesh_functions,
    view_transformations::position_world_to_clip,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var icon_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(1)
var icon_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(2)
var<uniform> icon_params: vec4<f32>;

struct IconVertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) tex_coord: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct IconVaryings {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vertex(vertex: IconVertex) -> IconVaryings {
    var out: IconVaryings;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
    out.position = position_world_to_clip(world_pos.xyz);
    out.tex_coord = vertex.tex_coord;
    out.color = vertex.color;
    return out;
}

@fragment
fn fragment(in: IconVaryings) -> @location(0) vec4<f32> {
    let texel = textureSample(icon_texture, icon_sampler, in.tex_coord);
    if icon_params.x > 0.5 {
        let distance = texel.r;
        let aa = max(fwidth(distance), 0.001);
        let alpha = smoothstep(0.5 - aa, 0.5 + aa, distance) * in.color.a;
        if alpha < 0.005 {
            discard;
        }
        return vec4<f32>(in.color.rgb, alpha);
    }

    let color = texel * in.color;
    if color.a < 0.005 {
        discard;
    }
    return color;
}
