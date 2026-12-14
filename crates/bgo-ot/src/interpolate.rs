//! Displacement interpolation along an entropic transport plan.
//!
//! Sinkhorn returns a dense coupling, but a scene needs one path per particle.
//! The path here is taken from the plan's hard assignment: each source particle
//! follows the target it sends most of its mass to, and moves in a straight line
//! at constant speed,
//!
//! ```text
//! x_i(t) = (1 - t) * x_i + t * y_{pi(i)}
//! ```
//!
//! so `t = 0` is the source set exactly and `t = 1` is that target set exactly.
//! The line is the geodesic of the transport metric, which is what makes the
//! distance to the target fall linearly in `t`.
//!
//! This is a hard assignment, not the full entropic interpolation (which would
//! spread one source over several targets). The report keeps both numbers
//! apart: the coupling's own cost is the entropic plan's cost, and `w2` here is
//! the cost of the assignment the paths actually follow. When the coupling is
//! nearly a permutation the two agree; `Displacement::w2` is never used in place
//! of the plan cost that `docs/validation.md` pins.

/// Per-particle straight-line paths derived from a coupling.
#[derive(Debug, Clone, PartialEq)]
pub struct Displacement {
    source: Vec<f64>,
    target: Vec<f64>,
    dimension: usize,
    matching: Vec<usize>,
    masses: Vec<f64>,
    w2: f64,
    max_displacement: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterpolateError {
    Empty,
    DimensionMismatch,
    PlanShape,
    DegenerateRow,
    NonFinite,
    InvalidTime,
    InvalidFrames,
}

impl std::fmt::Display for InterpolateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "both particle sets must be non-empty"),
            Self::DimensionMismatch => write!(f, "particle sets have different dimensions"),
            Self::PlanShape => write!(f, "the plan is not a source-by-target matrix"),
            Self::DegenerateRow => write!(f, "a source particle sends no mass anywhere"),
            Self::NonFinite => write!(f, "particles and plans must be finite"),
            Self::InvalidTime => write!(f, "the interpolation time must lie in [0, 1]"),
            Self::InvalidFrames => write!(f, "at least two frames are needed"),
        }
    }
}

impl std::error::Error for InterpolateError {}

impl Displacement {
    /// Derive one path per source particle from `plan` (row-major, source by
    /// target). Ties in the assignment break to the lowest target index, so the
    /// result does not depend on the platform's maximum.
    pub fn from_coupling(
        source: &[Vec<f64>],
        target: &[Vec<f64>],
        plan: &[f64],
    ) -> Result<Self, InterpolateError> {
        if source.is_empty() || target.is_empty() {
            return Err(InterpolateError::Empty);
        }
        let dimension = source[0].len();
        if dimension == 0
            || target[0].len() != dimension
            || source.iter().any(|point| point.len() != dimension)
            || target.iter().any(|point| point.len() != dimension)
        {
            return Err(InterpolateError::DimensionMismatch);
        }
        let (rows, columns) = (source.len(), target.len());
        if plan.len() != rows * columns {
            return Err(InterpolateError::PlanShape);
        }
        if source
            .iter()
            .chain(target)
            .flat_map(|point| point.iter())
            .chain(plan.iter())
            .any(|value| !value.is_finite())
        {
            return Err(InterpolateError::NonFinite);
        }

        let mut matching = Vec::with_capacity(rows);
        let mut masses = Vec::with_capacity(rows);
        for row in 0..rows {
            let entries = &plan[row * columns..(row + 1) * columns];
            let mut best = 0usize;
            for (column, value) in entries.iter().enumerate() {
                // Strictly greater keeps the first index on an exact tie.
                if *value > entries[best] {
                    best = column;
                }
            }
            let mass = entries.iter().sum::<f64>();
            if mass.is_nan() || mass <= 0.0 {
                return Err(InterpolateError::DegenerateRow);
            }
            matching.push(best);
            masses.push(mass);
        }

        let source_flat = flatten(source, dimension);
        let target_flat = flatten(target, dimension);
        let mut squared: f64 = 0.0;
        let mut max_displacement: f64 = 0.0;
        for (row, &column) in matching.iter().enumerate() {
            let mut distance = 0.0;
            for axis in 0..dimension {
                let difference =
                    source_flat[row * dimension + axis] - target_flat[column * dimension + axis];
                distance += difference * difference;
            }
            squared += masses[row] * distance;
            max_displacement = max_displacement.max(distance.sqrt());
        }
        let total_mass = masses.iter().sum::<f64>();
        let w2 = if total_mass > 0.0 {
            (squared / total_mass).max(0.0).sqrt()
        } else {
            0.0
        };

        Ok(Self {
            source: source_flat,
            target: target_flat,
            dimension,
            matching,
            masses,
            w2,
            max_displacement,
        })
    }

    pub fn particle_count(&self) -> usize {
        self.matching.len()
    }

    pub fn target_count(&self) -> usize {
        self.target.len() / self.dimension
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Source particle `i` moves to this target index.
    pub fn matching(&self) -> &[usize] {
        &self.matching
    }

    /// The assignment's Wasserstein-2 distance at `t = 0`, in the units of the
    /// particle coordinates. Not the entropic plan's cost.
    pub fn w2(&self) -> f64 {
        self.w2
    }

    pub fn max_displacement(&self) -> f64 {
        self.max_displacement
    }

    /// Flat, particle-major source cloud (`particle_count * dimension`).
    pub fn source(&self) -> &[f64] {
        &self.source
    }

    /// Flat, particle-major target cloud.
    pub fn target(&self) -> &[f64] {
        &self.target
    }

    /// Straight-line displacement of each source particle.
    pub fn displacement(&self) -> Vec<f64> {
        let mut flat = vec![0.0; self.source.len()];
        for (row, &column) in self.matching.iter().enumerate() {
            for axis in 0..self.dimension {
                let index = row * self.dimension + axis;
                flat[index] = self.target[column * self.dimension + axis] - self.source[index];
            }
        }
        flat
    }

    /// The cloud at time `t`, flat and particle-major.
    ///
    /// `t = 0` and `t = 1` return the source and the matched targets exactly.
    pub fn positions(&self, t: f64) -> Result<Vec<f64>, InterpolateError> {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err(InterpolateError::InvalidTime);
        }
        let keep = 1.0 - t;
        let mut flat = vec![0.0; self.source.len()];
        for (row, &column) in self.matching.iter().enumerate() {
            for axis in 0..self.dimension {
                let index = row * self.dimension + axis;
                flat[index] =
                    keep * self.source[index] + t * self.target[column * self.dimension + axis];
            }
        }
        Ok(flat)
    }

    /// `frames` evenly spaced clouds on `t in [0, 1]`, frame-major and flat.
    /// Frame 0 is the source set and the last frame is the matched target set.
    pub fn frames(&self, frames: usize) -> Result<Vec<f64>, InterpolateError> {
        if frames < 2 {
            return Err(InterpolateError::InvalidFrames);
        }
        let stride = self.source.len();
        let mut flat = Vec::with_capacity(frames * stride);
        for frame in 0..frames {
            let t = frame as f64 / (frames - 1) as f64;
            flat.extend(self.positions(t)?);
        }
        Ok(flat)
    }

    /// Distance to the target along the path. Falls exactly linearly in `t`
    /// because every particle moves at constant speed.
    pub fn distance_at(&self, t: f64) -> Result<f64, InterpolateError> {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err(InterpolateError::InvalidTime);
        }
        Ok((1.0 - t) * self.w2)
    }

    /// Share of each particle's displacement energy along `direction`, in
    /// `[0, 1]`. A zero displacement returns 0, so the scene can colour it as
    /// stationary rather than as a direction it never moved in.
    pub fn direction_share(&self, direction: &[f64]) -> Result<Vec<f64>, InterpolateError> {
        if direction.len() != self.dimension {
            return Err(InterpolateError::DimensionMismatch);
        }
        if direction.iter().any(|value| !value.is_finite()) {
            return Err(InterpolateError::NonFinite);
        }
        let norm = direction
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if norm.is_nan() || norm <= 0.0 {
            return Err(InterpolateError::DegenerateRow);
        }
        let displacement = self.displacement();
        let mut shares = Vec::with_capacity(self.particle_count());
        for row in 0..self.particle_count() {
            let mut along = 0.0;
            let mut total = 0.0;
            for axis in 0..self.dimension {
                let value = displacement[row * self.dimension + axis];
                along += value * direction[axis] / norm;
                total += value * value;
            }
            shares.push(if total > 0.0 {
                (along * along / total).clamp(0.0, 1.0)
            } else {
                0.0
            });
        }
        Ok(shares)
    }

    /// Mass the plan gives source particle `i`.
    pub fn masses(&self) -> &[f64] {
        &self.masses
    }
}

fn flatten(points: &[Vec<f64>], dimension: usize) -> Vec<f64> {
    let mut flat = Vec::with_capacity(points.len() * dimension);
    for point in points {
        flat.extend_from_slice(point);
    }
    flat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinkhorn::sinkhorn_coupling;
    use std::time::Instant;

    fn points_x() -> Vec<Vec<f64>> {
        vec![
            vec![0.0, 0.0],
            vec![0.25, 0.4],
            vec![0.5, -0.3],
            vec![0.75, 0.1],
            vec![1.0, 0.6],
        ]
    }

    fn points_y() -> Vec<Vec<f64>> {
        vec![
            vec![0.1, -0.05],
            vec![0.3, 0.35],
            vec![0.55, -0.2],
            vec![0.7, 0.2],
            vec![0.95, 0.5],
        ]
    }

    fn quadratic_cost(source: &[Vec<f64>], target: &[Vec<f64>]) -> Vec<f64> {
        let mut cost = Vec::with_capacity(source.len() * target.len());
        for first in source {
            for second in target {
                cost.push(
                    first
                        .iter()
                        .zip(second)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>(),
                );
            }
        }
        cost
    }

    fn coupling(source: &[Vec<f64>], target: &[Vec<f64>]) -> Vec<f64> {
        let cost = quadratic_cost(source, target);
        let weights = vec![1.0 / source.len() as f64; source.len()];
        sinkhorn_coupling(&weights, &weights, &cost, 1.0e-2, 1.0e-9, 20_000)
            .expect("plan")
            .plan
    }

    fn deterministic_cloud(count: usize, mean: [f64; 2], sd: [f64; 2], seed: u64) -> Vec<Vec<f64>> {
        let mut state = seed;
        let mut normal = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut value = state;
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let first = ((value ^ (value >> 31)) >> 11) as f64 / ((1u64 << 53) as f64);
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut second = state;
            second = (second ^ (second >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            second = (second ^ (second >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let other = ((second ^ (second >> 31)) >> 11) as f64 / ((1u64 << 53) as f64);
            let unit = (1.0 - first).max(1.0e-16);
            (-2.0 * unit.ln()).sqrt() * (2.0 * std::f64::consts::PI * other).cos()
        };
        (0..count)
            .map(|_| {
                let first = normal();
                let second = normal();
                vec![mean[0] + sd[0] * first, mean[1] + sd[1] * second]
            })
            .collect()
    }

    #[test]
    fn the_paths_hit_both_endpoints_exactly() {
        let (source, target) = (points_x(), points_y());
        let plan = coupling(&source, &target);
        let displacement = Displacement::from_coupling(&source, &target, &plan).expect("paths");

        let start = displacement.positions(0.0).expect("t=0");
        for (row, point) in source.iter().enumerate() {
            for (axis, value) in point.iter().enumerate() {
                assert_eq!(
                    start[row * 2 + axis].to_bits(),
                    value.to_bits(),
                    "row {row} axis {axis} is not the source bit for bit"
                );
            }
        }

        let end = displacement.positions(1.0).expect("t=1");
        for (row, &column) in displacement.matching().iter().enumerate() {
            for (axis, value) in target[column].iter().enumerate() {
                assert_eq!(
                    end[row * 2 + axis].to_bits(),
                    value.to_bits(),
                    "row {row} does not land on its assigned target"
                );
            }
        }

        let frames = displacement.frames(7).expect("frames");
        assert_eq!(frames.len(), 7 * source.len() * 2);
        assert_eq!(frames[..source.len() * 2], start[..]);
        assert_eq!(
            frames[frames.len() - source.len() * 2..],
            end[..],
            "the last frame is the matched target set"
        );
    }

    #[test]
    fn a_pure_shift_moves_in_a_straight_line_and_closes_linearly() {
        // Two identical clouds under a common shift, coupled by the identity
        // plan: every particle travels the same vector, so the path is the
        // geodesic and the distance to the target is linear in t.
        let source = points_x();
        let shift = [0.02, -0.05];
        let target = source
            .iter()
            .map(|point| vec![point[0] + shift[0], point[1] + shift[1]])
            .collect::<Vec<_>>();
        let mut plan = vec![0.0; source.len() * target.len()];
        for row in 0..source.len() {
            plan[row * source.len() + row] = 1.0 / source.len() as f64;
        }
        let displacement = Displacement::from_coupling(&source, &target, &plan).expect("paths");
        let expected = (shift[0] * shift[0] + shift[1] * shift[1]).sqrt();
        assert!((displacement.w2() - expected).abs() <= 1.0e-15);
        assert_eq!(displacement.matching(), &[0, 1, 2, 3, 4]);

        let mut previous = f64::INFINITY;
        for frame in 0..=10 {
            let t = frame as f64 / 10.0;
            let distance = displacement.distance_at(t).expect("distance");
            assert!(
                (distance - (1.0 - t) * expected).abs() <= 1.0e-15,
                "t {t}: {distance} is not on the line"
            );
            assert!(distance < previous);
            previous = distance;
        }
        assert!(previous.abs() <= 1.0e-15);

        // Every particle moves by exactly the shift, so its share along the
        // shift direction is one and along the perpendicular is zero.
        let along = displacement
            .direction_share(&shift)
            .expect("share along the shift");
        assert!(along.iter().all(|share| (*share - 1.0).abs() <= 1.0e-15));
        let across = displacement
            .direction_share(&[-shift[1], shift[0]])
            .expect("share across the shift");
        assert!(across.iter().all(|share| *share <= 1.0e-15));
    }

    #[test]
    fn the_same_plan_and_clouds_reproduce_the_same_paths() {
        let (source, target) = (points_x(), points_y());
        let plan = coupling(&source, &target);
        let first = Displacement::from_coupling(&source, &target, &plan).expect("paths");
        let second = Displacement::from_coupling(&source, &target, &plan).expect("paths");
        assert_eq!(first, second);
        assert_eq!(
            first.frames(9).expect("frames"),
            second.frames(9).expect("frames")
        );

        // An exact tie breaks to the lowest target index, not to whichever the
        // platform's maximum happens to return.
        let source = vec![vec![0.0], vec![1.0]];
        let target = vec![vec![0.5], vec![0.5]];
        let plan = vec![0.5, 0.5, 0.5, 0.5];
        let tied = Displacement::from_coupling(&source, &target, &plan).expect("paths");
        assert_eq!(tied.matching(), &[0, 0]);
    }

    #[test]
    fn a_thousand_particles_fit_the_scene_frame_budget() {
        let source = deterministic_cloud(1_000, [1.002, 5.5], [0.004, 0.05], 0x5eed_0001);
        let target = deterministic_cloud(1_000, [1.006, 5.52], [0.0045, 0.06], 0x5eed_0002);
        let cost = quadratic_cost(&source, &target);
        let weights = vec![1.0 / source.len() as f64; source.len()];
        // 12 entropic sweeps are enough for the assignment used here; the scene
        // computes the coupling once, then only calls `frames` per animation.
        let plan = sinkhorn_coupling(&weights, &weights, &cost, 5.0e-2, 1.0e-9, 4_000)
            .expect("plan")
            .plan;
        let displacement = Displacement::from_coupling(&source, &target, &plan).expect("paths");

        let started = Instant::now();
        let frames = displacement.frames(61).expect("frames");
        let elapsed = started.elapsed();
        let per_frame = elapsed.as_secs_f64() * 1.0e3 / 60.0;
        println!(
            "1000 particles, 60 frames: {:.2} ms total, {:.3} ms per frame",
            elapsed.as_secs_f64() * 1.0e3,
            per_frame
        );
        assert_eq!(frames.len(), 61 * 1_000 * 2);
        assert!(
            per_frame < 16.0,
            "per-frame cost {per_frame:.3} ms exceeds a 60 fps budget"
        );
    }

    #[test]
    fn malformed_inputs_are_refused() {
        let source = vec![vec![0.0, 0.0]];
        let target = vec![vec![1.0, 1.0]];
        assert_eq!(
            Displacement::from_coupling(&[], &target, &[1.0]),
            Err(InterpolateError::Empty)
        );
        assert_eq!(
            Displacement::from_coupling(&source, &[vec![1.0]], &[1.0]),
            Err(InterpolateError::DimensionMismatch)
        );
        assert_eq!(
            Displacement::from_coupling(&source, &target, &[1.0, 2.0]),
            Err(InterpolateError::PlanShape)
        );
        assert_eq!(
            Displacement::from_coupling(&source, &target, &[0.0]),
            Err(InterpolateError::DegenerateRow)
        );
        assert_eq!(
            Displacement::from_coupling(&source, &target, &[f64::NAN]),
            Err(InterpolateError::NonFinite)
        );
        let paths = Displacement::from_coupling(&source, &target, &[1.0]).expect("paths");
        assert_eq!(paths.positions(-0.1), Err(InterpolateError::InvalidTime));
        assert_eq!(paths.positions(1.1), Err(InterpolateError::InvalidTime));
        assert_eq!(paths.frames(1), Err(InterpolateError::InvalidFrames));
        assert_eq!(
            paths.direction_share(&[1.0, 0.0, 0.0]),
            Err(InterpolateError::DimensionMismatch)
        );
        assert_eq!(
            paths.direction_share(&[0.0, 0.0]),
            Err(InterpolateError::DegenerateRow)
        );
    }
}
