//! Style transition timing and runtime transition state.

use super::value::StyleInterpolatable;

// ---------------------------------------------------------------------------
// Style transitions
// ---------------------------------------------------------------------------

/// Transition timing specification.
///
/// Mirrors Mapbox GL JS `TransitionSpecification`:
/// ```json
/// { "duration": 300, "delay": 0 }
/// ```
///
/// Both values are in **seconds** (Mapbox uses milliseconds — we convert
/// at the JSON-parsing boundary).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransitionSpec {
    /// Transition duration in seconds.  Default: `0.3` (300 ms).
    pub duration: f32,
    /// Delay before the transition begins, in seconds.  Default: `0.0`.
    pub delay: f32,
}

impl Default for TransitionSpec {
    fn default() -> Self {
        Self {
            duration: 0.3,
            delay: 0.0,
        }
    }
}

impl TransitionSpec {
    /// A zero-duration transition (instant snap).
    pub const INSTANT: Self = Self {
        duration: 0.0,
        delay: 0.0,
    };

    /// Returns `true` when `duration + delay > 0`.
    pub fn is_active(&self) -> bool {
        self.duration > 0.0 || self.delay > 0.0
    }
}

/// Cubic ease-in-out curve matching Mapbox's `easeCubicInOut`.
///
/// Maps `t ∈ [0, 1]` to a smoothly accelerating/decelerating value.
pub(crate) fn ease_cubic_in_out(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 {
        4.0 * t * t * t
    } else {
        let f = 2.0 * t - 2.0;
        0.5 * f * f * f + 1.0
    }
}

/// A single property undergoing a timed transition.
///
/// Holds the prior value, the target value, and the timing window.
/// Call [`resolve`](Self::resolve) each frame to get the interpolated
/// output.
#[derive(Debug, Clone)]
pub struct Transitioning<T: StyleInterpolatable> {
    /// Value we are transitioning **from** (captured at the moment the
    /// property changed).
    prior: T,
    /// Value we are transitioning **to**.
    target: T,
    /// Monotonic time (seconds) at which the transition begins (after delay).
    begin: f64,
    /// Monotonic time (seconds) at which the transition ends.
    end: f64,
}

impl<T: StyleInterpolatable> Transitioning<T> {
    /// Create a new transition.
    ///
    /// - `prior`: the value before the change.
    /// - `target`: the new value.
    /// - `now`: current monotonic time (seconds).
    /// - `spec`: transition timing.
    pub fn new(prior: T, target: T, now: f64, spec: &TransitionSpec) -> Self {
        let begin = now + spec.delay as f64;
        let end = begin + spec.duration as f64;
        Self {
            prior,
            target,
            begin,
            end,
        }
    }

    /// Create a completed (instant) transition.
    pub fn settled(value: T) -> Self {
        Self {
            prior: value.clone(),
            target: value,
            begin: 0.0,
            end: 0.0,
        }
    }

    /// Resolve the current interpolated value.
    pub fn resolve(&self, now: f64) -> T {
        if now >= self.end {
            return self.target.clone();
        }
        if now < self.begin {
            return self.prior.clone();
        }
        let duration = self.end - self.begin;
        if duration <= 0.0 {
            return self.target.clone();
        }
        let t = ((now - self.begin) / duration) as f32;
        T::interpolate(&self.prior, &self.target, ease_cubic_in_out(t))
    }

    /// Returns `true` when the transition is still in progress.
    pub fn is_active(&self, now: f64) -> bool {
        now < self.end
    }

    /// The target value (what we're transitioning toward).
    pub fn target(&self) -> &T {
        &self.target
    }

    /// Update the target, restarting the transition from the current
    /// interpolated value.
    pub fn retarget(&mut self, new_target: T, now: f64, spec: &TransitionSpec) {
        let current = self.resolve(now);
        self.prior = current;
        self.target = new_target;
        self.begin = now + spec.delay as f64;
        self.end = self.begin + spec.duration as f64;
    }
}

/// Per-layer transition state for all transitionable paint properties.
///
/// Stores a [`Transitioning`] wrapper for each property that supports
/// transitions.  The engine updates this state each frame in the
/// style-evaluation loop.
#[derive(Debug, Clone)]
pub struct LayerTransitionState {
    /// The transition spec to use for this layer's properties.
    pub spec: TransitionSpec,
    /// Layer opacity transition.
    pub opacity: Transitioning<f32>,
    /// Primary fill/stroke/circle colour transition.
    pub color: Transitioning<[f32; 4]>,
    /// Secondary colour (outline, stroke).
    pub secondary_color: Transitioning<[f32; 4]>,
    /// Primary width (line width, circle radius, outline width).
    pub width: Transitioning<f32>,
    /// Fill-extrusion height.
    pub height: Transitioning<f32>,
    /// Fill-extrusion base.
    pub base: Transitioning<f32>,
}

impl LayerTransitionState {
    /// Create initial (settled) state from evaluated property values.
    pub fn from_initial(
        spec: TransitionSpec,
        opacity: f32,
        color: [f32; 4],
        secondary_color: [f32; 4],
        width: f32,
        height: f32,
        base: f32,
    ) -> Self {
        Self {
            spec,
            opacity: Transitioning::settled(opacity),
            color: Transitioning::settled(color),
            secondary_color: Transitioning::settled(secondary_color),
            width: Transitioning::settled(width),
            height: Transitioning::settled(height),
            base: Transitioning::settled(base),
        }
    }

    /// Update a property, starting a transition if the value changed.
    fn update_f32(trans: &mut Transitioning<f32>, new_val: f32, now: f64, spec: &TransitionSpec) {
        if (trans.target() - new_val).abs() > 1e-6 {
            trans.retarget(new_val, now, spec);
        }
    }

    fn update_color(
        trans: &mut Transitioning<[f32; 4]>,
        new_val: [f32; 4],
        now: f64,
        spec: &TransitionSpec,
    ) {
        let old = trans.target();
        let diff = (old[0] - new_val[0]).abs()
            + (old[1] - new_val[1]).abs()
            + (old[2] - new_val[2]).abs()
            + (old[3] - new_val[3]).abs();
        if diff > 1e-5 {
            trans.retarget(new_val, now, spec);
        }
    }

    /// Update all properties from freshly evaluated values.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        now: f64,
        opacity: f32,
        color: [f32; 4],
        secondary_color: [f32; 4],
        width: f32,
        height: f32,
        base: f32,
    ) {
        let spec = self.spec;
        Self::update_f32(&mut self.opacity, opacity, now, &spec);
        Self::update_color(&mut self.color, color, now, &spec);
        Self::update_color(&mut self.secondary_color, secondary_color, now, &spec);
        Self::update_f32(&mut self.width, width, now, &spec);
        Self::update_f32(&mut self.height, height, now, &spec);
        Self::update_f32(&mut self.base, base, now, &spec);
    }

    /// Resolve all transitioned values for the current time.
    pub fn resolve(&self, now: f64) -> ResolvedTransitions {
        ResolvedTransitions {
            opacity: self.opacity.resolve(now),
            color: self.color.resolve(now),
            secondary_color: self.secondary_color.resolve(now),
            width: self.width.resolve(now),
            height: self.height.resolve(now),
            base: self.base.resolve(now),
        }
    }

    /// Returns `true` if any property is still mid-transition.
    pub fn has_active_transitions(&self, now: f64) -> bool {
        self.opacity.is_active(now)
            || self.color.is_active(now)
            || self.secondary_color.is_active(now)
            || self.width.is_active(now)
            || self.height.is_active(now)
            || self.base.is_active(now)
    }
}

/// Snapshot of all resolved transition values for a single layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedTransitions {
    /// Resolved opacity.
    pub opacity: f32,
    /// Resolved primary colour.
    pub color: [f32; 4],
    /// Resolved secondary colour (e.g. outline).
    pub secondary_color: [f32; 4],
    /// Resolved width.
    pub width: f32,
    /// Resolved height.
    pub height: f32,
    /// Resolved base height.
    pub base: f32,
}

