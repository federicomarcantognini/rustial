//! Background drop service.
//!
//! Some hot-path replacements in `engine_update` swap an `Arc<Vec<T>>`
//! with a new value, leaving the previous Arc's strong count at zero.
//! Dropping it triggers a cascade of `free()` calls — for the terrain
//! materialised meshes + hillshade rasters this freed ~150 × 256 KiB
//! buffers per swap (≈ 38 MB), producing 50–75 ms outliers inside
//! `engine_update.cache.terr` measured on `bevy_flyto_terrain`.
//!
//! This module owns a single OS thread that drains an mpsc channel of
//! `Box<dyn Any + Send>` and lets each box drop on that worker thread.
//! Callers swap the old value onto the channel via [`defer_drop`] and
//! return to the hot path in ~µs instead of 50 ms.
//!
//! The thread is started lazily on first use and survives the rest of
//! the process; there is no explicit shutdown because the cost of
//! letting the worker keep an open mpsc receiver is negligible.
//!
//! Browsers cannot spawn threads, so on `wasm32` values drop in place.

#[cfg(not(target_arch = "wasm32"))]
use std::{
    any::Any,
    sync::{
        mpsc::{channel, Sender},
        OnceLock,
    },
};

/// Boxed value waiting to be dropped by the background worker.
#[cfg(not(target_arch = "wasm32"))]
type DropBox = Box<dyn Any + Send + 'static>;

#[cfg(not(target_arch = "wasm32"))]
static SENDER: OnceLock<Sender<DropBox>> = OnceLock::new();

#[cfg(not(target_arch = "wasm32"))]
fn sender() -> &'static Sender<DropBox> {
    SENDER.get_or_init(|| {
        let (tx, rx) = channel::<DropBox>();
        std::thread::Builder::new()
            .name("rustial-bg-drop".to_owned())
            .spawn(move || {
                // The loop ends if the channel is disconnected — i.e.
                // never during normal program lifetime because the
                // global `SENDER` keeps a copy of the sender alive for
                // the process's lifetime.
                while let Ok(item) = rx.recv() {
                    drop(item);
                }
            })
            .expect("spawn background drop thread");
        tx
    })
}

/// Hand off `value` to a background thread for dropping.
///
/// If the worker channel is unexpectedly closed, the value is dropped
/// on the current thread as a fallback.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn defer_drop<T: Send + 'static>(value: T) {
    let boxed: DropBox = Box::new(value);
    if let Err(err) = sender().send(boxed) {
        // Fallback: drop synchronously if the worker is gone.
        drop(err.0);
    }
}

/// Drop `value` on the current thread; browsers have no worker to hand it to.
#[cfg(target_arch = "wasm32")]
#[inline]
pub fn defer_drop<T: Send + 'static>(value: T) {
    drop(value);
}
