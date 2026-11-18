use naga::back::hlsl::{BindTarget, Options, PipelineOptions, Writer};
use naga::valid::{Capabilities, ValidationFlags, Validator};

fn assert_offsets_applied_once(source: &str) {
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap();
    let options = Options {
        special_constants_binding: Some(BindTarget::default()),
        ..Options::default()
    };
    let mut output = String::new();
    Writer::new(&mut output, &options, &PipelineOptions::default())
        .write(&module, &info, None)
        .unwrap();
    for builtin in ["first_vertex", "first_instance"] {
        assert_eq!(
            output.matches(&format!("_NagaConstants.{builtin}")).count(),
            1,
            "A baked builtin alias must not apply the draw offset again:\n{output}"
        );
    }
}

#[test]
fn named_struct_builtin_aliases_apply_draw_offsets_once() {
    assert_offsets_applied_once(
        r#"
struct Input {
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
}

@vertex
fn main(input: Input) -> @builtin(position) vec4<f32> {
    let vid = input.vertex;
    let iid = input.instance;
    return vec4<f32>(f32(vid), f32(iid), 0.0, 1.0);
}
"#,
    );
}

#[test]
fn named_direct_builtin_aliases_preserve_draw_offsets() {
    assert_offsets_applied_once(
        r#"
@vertex
fn main(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
) -> @builtin(position) vec4<f32> {
    let vid = vertex;
    let iid = instance;
    return vec4<f32>(f32(vid), f32(iid), 0.0, 1.0);
}
"#,
    );
}
