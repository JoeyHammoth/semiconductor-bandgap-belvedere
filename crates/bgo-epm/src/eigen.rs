//! Symmetric eigensolvers: Householder tridiagonalisation with implicit QL,
//! and block Lanczos for the lowest bands.
//!
//! Both solvers are deterministic and use no unsafe code. The dense QL solver
//! returns all eigenvalues; block Lanczos returns the lowest `count` Ritz
//! values and preserves degeneracies by propagating a block of vectors.

use std::f64::consts::PI;

/// Eigenvalues of a real-symmetric row-major matrix in ascending order.
///
/// Householder reflections reduce the matrix to tridiagonal form in place,
/// then the implicit QL algorithm with Wilkinson shifts finds all eigenvalues.
pub fn symmetric_eigenvalues(matrix: &[f64], n: usize) -> Vec<f64> {
    assert_eq!(matrix.len(), n * n, "matrix length must be n*n");
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![matrix[0]];
    }
    let (diagonal, subdiagonal) = tridiagonalize(matrix, n);
    ql_eigenvalues(diagonal, subdiagonal)
}

/// Householder reduction of a real-symmetric matrix to tridiagonal form.
///
/// Returns `(diagonal, subdiagonal)` where `subdiagonal[i]` is the
/// `(i, i+1)` entry and `subdiagonal[n-1] = 0`.
fn tridiagonalize(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = matrix.to_vec();
    let mut diagonal = vec![0.0_f64; n];
    let mut subdiagonal = vec![0.0_f64; n];

    for k in 0..n.saturating_sub(2) {
        let start = k + 1;
        let m = n - start;
        let mut norm_squared = 0.0_f64;
        for i in start..n {
            let value = a[i * n + k];
            norm_squared += value * value;
        }
        if norm_squared == 0.0 {
            continue;
        }
        let x0 = a[start * n + k];
        let norm = norm_squared.sqrt();
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let beta = -sign * norm;

        // Householder vector v = x - beta e_1, normalised so that v[0] = 1.
        let mut v = vec![0.0_f64; m];
        v[0] = x0 - beta;
        for i in 1..m {
            v[i] = a[(start + i) * n + k];
        }
        let v_norm_squared: f64 = v.iter().map(|value| value * value).sum();
        if v_norm_squared == 0.0 {
            continue;
        }
        let tau = 2.0 / v_norm_squared;

        // p = tau * A_sub * v
        let mut p = vec![0.0_f64; m];
        for row in 0..m {
            let mut sum = 0.0_f64;
            for col in 0..m {
                sum += a[(start + row) * n + (start + col)] * v[col];
            }
            p[row] = tau * sum;
        }
        // w = p - (0.5 * tau * (p . v)) * v
        let dot: f64 = p.iter().zip(&v).map(|(left, right)| left * right).sum();
        let factor = 0.5 * tau * dot;
        let mut w = vec![0.0_f64; m];
        for i in 0..m {
            w[i] = p[i] - factor * v[i];
        }
        // A_sub -= v w^T + w v^T
        for row in 0..m {
            for col in 0..m {
                let index = (start + row) * n + (start + col);
                a[index] -= v[row] * w[col] + w[row] * v[col];
            }
        }
        // The transformed column is now beta * e_1.
        a[start * n + k] = beta;
        a[k * n + start] = beta;
        for i in (start + 1)..n {
            a[i * n + k] = 0.0;
            a[k * n + i] = 0.0;
        }
    }

    for i in 0..n {
        diagonal[i] = a[i * n + i];
    }
    for i in 0..n.saturating_sub(1) {
        subdiagonal[i] = a[(i + 1) * n + i];
    }
    subdiagonal[n - 1] = 0.0;
    (diagonal, subdiagonal)
}

/// Implicit QL algorithm for the eigenvalues of a symmetric tridiagonal matrix.
fn ql_eigenvalues(mut d: Vec<f64>, mut e: Vec<f64>) -> Vec<f64> {
    let n = d.len();
    if n == 0 {
        return Vec::new();
    }
    for l in 0..n {
        let mut iterations = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let scale = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * scale || e[m] == 0.0 {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iterations += 1;
            assert!(iterations <= 100, "implicit QL did not converge");
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let mut s = 1.0_f64;
            let mut c = 1.0_f64;
            let mut p = 0.0_f64;
            let mut i = m;
            while i > l {
                let index = i - 1;
                let f = s * e[index];
                let b = c * e[index];
                r = f.hypot(g);
                e[i] = r;
                if r == 0.0 {
                    d[i] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i] - p;
                r = (d[index] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i] = g + p;
                g = c * r - b;
                i -= 1;
            }
            if r == 0.0 && i > l {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    d.sort_by(|left, right| left.total_cmp(right));
    d
}

/// Deterministic pseudo-random unit vector source for Lanczos starts.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64) / 9_007_199_254_740_992.0
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn normalize(vector: &mut [f64]) {
    let norm = dot(vector, vector).sqrt();
    if norm > 0.0 {
        for value in vector.iter_mut() {
            *value /= norm;
        }
    }
}

fn matvec(matrix: &[f64], n: usize, vector: &[f64]) -> Vec<f64> {
    let mut output = vec![0.0_f64; n];
    for row in 0..n {
        let mut sum = 0.0_f64;
        for col in 0..n {
            sum += matrix[row * n + col] * vector[col];
        }
        output[row] = sum;
    }
    output
}

/// Orthonormalise a block against existing basis vectors (twice for stability).
fn orthogonalise(vectors: &mut [Vec<f64>], basis: &[Vec<f64>]) {
    for vector in vectors.iter_mut() {
        for _ in 0..2 {
            for b in basis {
                let projection = dot(vector, b);
                if projection != 0.0 {
                    for (value, b_value) in vector.iter_mut().zip(b) {
                        *value -= projection * b_value;
                    }
                }
            }
        }
    }
}

/// Orthonormalise the vectors within a block; returns the non-zero vectors.
fn orthonormalise_block(vectors: &mut [Vec<f64>]) -> Vec<Vec<f64>> {
    let mut result: Vec<Vec<f64>> = Vec::new();
    for vector in vectors.iter_mut() {
        orthogonalise(std::slice::from_mut(vector), &result);
        let norm = dot(vector, vector).sqrt();
        if norm > 1e-12 {
            for value in vector.iter_mut() {
                *value /= norm;
            }
            result.push(vector.clone());
        }
    }
    result
}

/// Lowest `count` eigenvalues of a real-symmetric matrix by block Lanczos
/// with full reorthogonalisation.
///
/// A block of four starting vectors is propagated so that degenerate
/// eigenvalues (for example the triply degenerate valence band at Gamma) are
/// represented. The projected matrix is diagonalised with the QL solver.
pub fn lanczos_lowest_eigenvalues(matrix: &[f64], n: usize, count: usize) -> Vec<f64> {
    assert_eq!(matrix.len(), n * n, "matrix length must be n*n");
    if n == 0 || count == 0 {
        return Vec::new();
    }
    let count = count.min(n);
    if n <= 64 {
        // For small matrices the full QL solve is exact and cheap; use it as
        // the deterministic reference for the projected Ritz problem too.
        let all = symmetric_eigenvalues(matrix, n);
        return all.into_iter().take(count).collect();
    }
    let block = 4.min(n);
    let steps = (count.div_ceil(block) + 24).min(n.div_ceil(block));
    let max_basis = (steps * block).min(n);

    let mut rng = SplitMix64(0x5eed_1234_abcd_9876);
    let mut initial: Vec<Vec<f64>> = Vec::new();
    for _ in 0..block {
        let vector: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        initial.push(vector);
    }
    let mut basis = orthonormalise_block(&mut initial);
    if basis.is_empty() {
        return Vec::new();
    }

    let mut previous_block: Vec<Vec<f64>> = Vec::new();
    let mut current_block: Vec<Vec<f64>> = std::mem::take(&mut basis);
    // The active starting block is already orthonormalised and is stored in
    // `basis` as the accumulated orthonormal basis.
    let mut accumulated: Vec<Vec<f64>> = current_block.clone();

    while accumulated.len() < max_basis {
        let mut next_block: Vec<Vec<f64>> = Vec::new();
        for q in &current_block {
            let w = matvec(matrix, n, q);
            next_block.push(w);
        }
        // Subtract projections onto the previous and current blocks.
        for w in next_block.iter_mut() {
            for _ in 0..2 {
                for b in previous_block.iter().chain(current_block.iter()) {
                    let projection = dot(w, b);
                    if projection != 0.0 {
                        for (value, b_value) in w.iter_mut().zip(b) {
                            *value -= projection * b_value;
                        }
                    }
                }
                for b in accumulated.iter() {
                    let projection = dot(w, b);
                    if projection != 0.0 {
                        for (value, b_value) in w.iter_mut().zip(b) {
                            *value -= projection * b_value;
                        }
                    }
                }
            }
        }
        let mut next = orthonormalise_block(&mut next_block);
        // Keep the basis at `max_basis` vectors.
        let remaining = max_basis.saturating_sub(accumulated.len());
        next.truncate(remaining);
        if next.is_empty() {
            break;
        }
        previous_block = std::mem::take(&mut current_block);
        current_block = next.clone();
        accumulated.extend(next);
    }

    let m = accumulated.len();
    if m == 0 {
        return symmetric_eigenvalues(matrix, n)
            .into_iter()
            .take(count)
            .collect();
    }
    // Project the matrix onto the Krylov basis: T_ij = q_i^T A q_j.
    let mut projected = vec![0.0_f64; m * m];
    let mut images: Vec<Vec<f64>> = Vec::with_capacity(m);
    for q in &accumulated {
        images.push(matvec(matrix, n, q));
    }
    for i in 0..m {
        for j in 0..m {
            projected[i * m + j] = dot(&accumulated[i], &images[j]);
        }
    }
    // Symmetrise against tiny round-off, then diagonalise.
    for i in 0..m {
        for j in (i + 1)..m {
            let average = 0.5 * (projected[i * m + j] + projected[j * m + i]);
            projected[i * m + j] = average;
            projected[j * m + i] = average;
        }
    }
    let mut ritz = symmetric_eigenvalues(&projected, m);
    ritz.truncate(count);
    ritz
}

/// Explicitly orthonormalise a vector; test helper.
#[allow(dead_code)]
pub(crate) fn normalise_for_test(vector: &mut [f64]) {
    normalize(vector);
}
