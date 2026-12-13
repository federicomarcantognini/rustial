//! Public robustness contract helpers.
//!
//! The engine keeps infallible convenience APIs for interactive hosts that
//! prefer clamping or ignoring invalid input, and exposes `try_*` variants for
//! production integrations that need explicit error reporting.

use thiserror::Error;

/// Error returned by fallible public APIs when host-provided input violates
/// the engine robustness contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum RobustnessError {
    /// A numeric parameter must be finite.
    #[error("parameter `{parameter}` must be finite")]
    NonFinite {
        /// Parameter name.
        parameter: &'static str,
    },
    /// A numeric parameter must be strictly positive.
    #[error("parameter `{parameter}` must be strictly positive")]
    NonPositive {
        /// Parameter name.
        parameter: &'static str,
    },
    /// A viewport dimension must be non-zero.
    #[error("viewport dimensions must be greater than zero")]
    EmptyViewport,
    /// A geographic bounds value is malformed.
    #[error("invalid geographic bounds: {reason}")]
    InvalidBounds {
        /// Static explanation of the invalid condition.
        reason: &'static str,
    },
    /// A min/max parameter pair is inconsistent.
    #[error("parameter `{min_parameter}` must be less than or equal to `{max_parameter}`")]
    InconsistentRange {
        /// Minimum parameter name.
        min_parameter: &'static str,
        /// Maximum parameter name.
        max_parameter: &'static str,
    },
}

/// Validate that a floating-point parameter is finite.
#[inline]
pub fn require_finite(parameter: &'static str, value: f64) -> Result<(), RobustnessError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(RobustnessError::NonFinite { parameter })
    }
}

/// Validate that a floating-point parameter is finite and strictly positive.
#[inline]
pub fn require_positive(parameter: &'static str, value: f64) -> Result<(), RobustnessError> {
    require_finite(parameter, value)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(RobustnessError::NonPositive { parameter })
    }
}

/// Validate that viewport dimensions are usable for projection math.
#[inline]
pub fn require_viewport(width: u32, height: u32) -> Result<(), RobustnessError> {
    if width == 0 || height == 0 {
        Err(RobustnessError::EmptyViewport)
    } else {
        Ok(())
    }
}
