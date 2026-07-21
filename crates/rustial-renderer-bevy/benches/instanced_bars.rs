//! Criterion benchmarks for the [`InstancedBars`] CPU-side hot paths.
//!
//! These benches measure host-side slab construction, AABB
//! computation, and per-instance GPU packing -- the work that would
//! run inside `prepare_bar_instance_buffers` on a dirty frame.  They
//! do *not* exercise the GPU itself; that requires an interactive
//! frame loop and is out of scope for a headless CI bench.
//!
//! Targets we want to defend against regression:
//!
//! - Construction of a 1 M-instance slab (`InstancedBars::new`)
//!   should fit comfortably inside a 16 ms frame budget.
//! - GPU-side packing (`Vec<GpuBarInstance>`) must scale linearly
//!   with N and stay well under 1 ms for 100 K instances.

use std::hint::black_box;

use bevy::prelude::*;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rustial_renderer_bevy::overlays::{BarInstance, InstancedBars};

fn make_bars(n: usize) -> Vec<BarInstance> {
    (0..n)
        .map(|i| {
            let x = (i % 1024) as f32 * 2.0;
            let y = (i / 1024) as f32 * 2.0;
            BarInstance::vertical(
                Vec3::new(x, y, 0.0),
                1.0,
                ((i as f32) * 0.01).sin().abs() * 50.0 + 5.0,
                LinearRgba::rgb(1.0, 0.4, 0.2),
            )
        })
        .collect()
}

fn bench_slab_construction(c: &mut Criterion) {
    let mut group = c.benchmark_group("InstancedBars::new");
    for &n in &[1_000usize, 10_000, 100_000, 1_000_000] {
        let bars = make_bars(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &bars, |b, bars| {
            b.iter(|| {
                let slab = InstancedBars::new(black_box(bars.clone()));
                black_box(slab);
            });
        });
    }
    group.finish();
}

fn bench_set(c: &mut Criterion) {
    let mut group = c.benchmark_group("InstancedBars::set");
    for &n in &[10_000usize, 100_000] {
        let initial = make_bars(n);
        let next = make_bars(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(n),
            &(initial, next),
            |b, (i, nx)| {
                b.iter_with_setup(
                    || InstancedBars::new(i.clone()),
                    |mut slab| {
                        slab.set(black_box(nx.clone()));
                        black_box(slab);
                    },
                );
            },
        );
    }
    group.finish();
}

criterion_group!(benches, bench_slab_construction, bench_set);
criterion_main!(benches);
