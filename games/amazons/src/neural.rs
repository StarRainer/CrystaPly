//! Single-position inference for the 8x8 Amazons policy and value network.
//! Convolution weights include frozen batch normalization and are stored HWIO.
use crate::evaluation::{distance_map, reach};
use crate::{Action, Board};
use std::convert::TryInto;

type Grid<const C: usize> = [[f32; C]; 100];

// Winograd F(4x4,3x3), Lavin & Gray, eq. 15, https://arxiv.org/abs/1509.09308.
// Four 6x6 tiles cover the padded 8x8 field, each yielding 4x4 outputs.
#[cfg(target_arch = "x86_64")]
mod tiles {
    use super::Grid;
    use std::arch::x86_64::*;

    // Interpolation nodes 0, ±A, ±B and infinity. Keeping both nonzero
    // magnitudes near one limits cancellation in the inverse transform.
    const A: f32 = 0.5;
    const B: f32 = 1.5;
    const U: f32 = A * A;
    const V: f32 = B * B;

    #[inline(always)]
    fn filter([x, y, z]: [f64; 3]) -> [f64; 6] {
        let (a, b, u, v) = (A as f64, B as f64, U as f64, V as f64);
        let left = 2. * u * (u - v);
        let right = 2. * v * (v - u);
        [
            x / (u * v),
            (x + u * z + a * y) / left,
            (x + u * z - a * y) / left,
            (x + v * z + b * y) / right,
            (x + v * z - b * y) / right,
            z,
        ]
    }

    pub fn pack<const N: usize>(w: &[[f32; N]]) -> Vec<[f32; 16]> {
        if !matches!(N, 32 | 48)
            || w.len() != 9 * N
            || !is_x86_feature_detected!("avx2")
            || !is_x86_feature_detected!("fma")
        {
            return Vec::new();
        }
        let mut weights = vec![[0.; 16]; 36 * N * N / 16];
        for ic in 0..N {
            for oc in 0..N {
                let row =
                    |y: usize| filter(std::array::from_fn(|x| w[(3 * y + x) * N + ic][oc] as f64));
                let rows = [row(0), row(1), row(2)];
                for x in 0..6 {
                    let col = filter(rows.map(|r| r[x]));
                    for (y, k) in col.iter().copied().enumerate() {
                        weights[((6 * y + x) * (N / 16) + oc / 16) * N + ic][oc % 16] = k as f32;
                    }
                }
            }
        }
        weights
    }

    #[inline(always)]
    fn input([a, b, c, d, e, f]: [f32; 6]) -> [f32; 6] {
        let p = e - V * c;
        let q = A * (d - V * b);
        let r = e - U * c;
        let s = B * (d - U * b);
        [
            U * V * a - (U + V) * c + e,
            p + q,
            p - q,
            r + s,
            r - s,
            U * V * b - (U + V) * d + f,
        ]
    }

    #[inline(always)]
    fn output([a, b, c, d, e, f]: [f32; 6]) -> [f32; 4] {
        [
            a + (b + c) + (d + e),
            A * (b - c) + B * (d - e),
            U * (b + c) + V * (d + e),
            f + A * U * (b - c) + B * V * (d - e),
        ]
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn convolve<const M: usize, const N: usize>(
        src: &Grid<M>,
        dst: &mut Grid<N>,
        weights: &[[f32; 16]],
        bias: &[f32; N],
        residual: bool,
    ) {
        assert!(matches!(N, 32 | 48) && M == N && weights.len() == 36 * (N / 16) * M);
        let mut xform = [[[0.; M]; 4]; 36];
        let mut prod = [[[0.; N]; 4]; 36];
        for (tile, offset) in [0, 4, 40, 44].iter().copied().enumerate() {
            let mut tmp = [[[0.; M]; 6]; 6];
            for y in 0..6 {
                let row = &src[offset + y * 10..offset + y * 10 + 6];
                for c in 0..M {
                    let v = input(std::array::from_fn(|x| row[x][c]));
                    for x in 0..6 {
                        tmp[x][y][c] = v[x];
                    }
                }
            }
            for x in 0..6 {
                for c in 0..M {
                    let v = input(std::array::from_fn(|y| tmp[x][y][c]));
                    for y in 0..6 {
                        xform[y * 6 + x][tile][c] = v[y];
                    }
                }
            }
        }
        for t in 0..36 {
            for block in 0..N / 16 {
                let mut acc = [[_mm256_setzero_ps(); 2]; 4];
                let begin = (t * (N / 16) + block) * M;
                for (i, w) in weights[begin..begin + M].iter().enumerate() {
                    // SAFETY: loads fit two consecutive vectors in a 16-lane row.
                    let (lo, hi) = unsafe {
                        (
                            _mm256_loadu_ps(w.as_ptr()),
                            _mm256_loadu_ps(w.as_ptr().add(8)),
                        )
                    };
                    for j in 0..4 {
                        let a = _mm256_set1_ps(xform[t][j][i]);
                        acc[j][0] = _mm256_fmadd_ps(a, lo, acc[j][0]);
                        acc[j][1] = _mm256_fmadd_ps(a, hi, acc[j][1]);
                    }
                }
                for (slot, v) in prod[t].iter_mut().zip(acc.iter()) {
                    // SAFETY: the blocks partition each pixel into 16-lane groups.
                    unsafe {
                        let p = slot.as_mut_ptr().add(block * 16);
                        _mm256_storeu_ps(p, v[0]);
                        _mm256_storeu_ps(p.add(8), v[1]);
                    }
                }
            }
        }
        for (tile, offset) in [11, 15, 51, 55].iter().copied().enumerate() {
            let mut tmp = [[[0.; N]; 6]; 4];
            for x in 0..6 {
                for c in 0..N {
                    let v = output(std::array::from_fn(|y| prod[y * 6 + x][tile][c]));
                    for y in 0..4 {
                        tmp[y][x][c] = v[y];
                    }
                }
            }
            for y in 0..4 {
                let row = &mut dst[offset + y * 10..offset + y * 10 + 4];
                for c in 0..N {
                    let v = output(std::array::from_fn(|x| tmp[y][x][c]));
                    for x in 0..4 {
                        let skip = if residual { row[x][c] } else { 0. };
                        row[x][c] = (bias[c] + v[x] + skip).max(0.);
                    }
                }
            }
        }
    }
}

struct Layer<const N: usize> {
    #[cfg(target_arch = "x86_64")]
    transformed: Vec<[f32; 16]>,
    weights: Vec<[f32; N]>,
    bias: [f32; N],
}

fn read_row<const N: usize>(input: &mut &[u8]) -> Result<[f32; N], &'static str> {
    let mut result = [0.0; N];
    for val in &mut result {
        let (word, tail) = input.split_first_chunk::<4>().ok_or("short model")?;
        *input = tail;
        *val = f32::from_le_bytes(*word);
        if !val.is_finite() {
            return Err("non-finite weight");
        }
    }
    Ok(result)
}

impl<const N: usize> Layer<N> {
    fn read(input: &mut &[u8], count: usize) -> Result<Self, &'static str> {
        let weights: Vec<[f32; N]> = (0..count)
            .map(|_| read_row(input))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            #[cfg(target_arch = "x86_64")]
            transformed: tiles::pack(&weights),
            weights,
            bias: read_row(input)?,
        })
    }

    fn apply<const M: usize>(&self, src: &Grid<M>, dst: &mut Grid<N>, residual: bool) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: feature detection guards the direct and transformed kernels.
            unsafe {
                if M == N && !self.transformed.is_empty() {
                    return tiles::convolve(src, dst, &self.transformed, &self.bias, residual);
                }
                if N == 24 {
                    return self.vectorized::<M, 3>(src, dst, residual);
                }
                if matches!(N, 16 | 32 | 48) {
                    return self.vectorized::<M, 2>(src, dst, residual);
                }
            }
        }
        self.portable(src, dst, residual);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn vectorized<const M: usize, const V: usize>(
        &self,
        src: &Grid<M>,
        dst: &mut Grid<N>,
        residual: bool,
    ) {
        use std::arch::x86_64::*;
        assert!(N.is_multiple_of(V * 8));
        for y in 0..8 {
            for x in [0, 4] {
                for base in (0..N).step_by(V * 8) {
                    // SAFETY: each group of V vectors fits exactly within one N-float
                    // pixel or weight row. Loads and stores permit unaligned pointers.
                    unsafe {
                        let mut sums = [std::array::from_fn::<_, V, _>(|i| {
                            _mm256_loadu_ps(self.bias.as_ptr().add(base + 8 * i))
                        }); 4];
                        for dy in 0..3 {
                            let start = (y + dy) * 10 + x;
                            let strip = src[start..start + 6].as_flattened();
                            let rows = &self.weights[dy * 3 * M..(dy + 1) * 3 * M];
                            for (k, row) in rows.iter().enumerate() {
                                let w = std::array::from_fn::<_, V, _>(|i| {
                                    _mm256_loadu_ps(row.as_ptr().add(base + 8 * i))
                                });
                                for (cell, sum) in sums.iter_mut().enumerate() {
                                    let a = _mm256_set1_ps(strip[k + M * cell]);
                                    for i in 0..V {
                                        sum[i] = _mm256_fmadd_ps(a, w[i], sum[i]);
                                    }
                                }
                            }
                        }
                        let at = (y + 1) * 10 + x + 1;
                        for (out, sum) in dst[at..at + 4].iter_mut().zip(sums) {
                            for (i, mut v) in sum.iter().copied().enumerate() {
                                let ptr = out.as_mut_ptr().add(base + 8 * i);
                                if residual {
                                    v = _mm256_add_ps(v, _mm256_loadu_ps(ptr));
                                }
                                _mm256_storeu_ps(ptr, _mm256_max_ps(v, _mm256_setzero_ps()));
                            }
                        }
                    }
                }
            }
        }
    }

    fn portable<const M: usize>(&self, src: &Grid<M>, dst: &mut Grid<N>, residual: bool) {
        // Use a one-cell zero border. Reuse each row of weights at four adjacent sites.
        for y in 0..8 {
            for x in [0, 4] {
                let mut sums = [self.bias; 4];
                let mut rows = self.weights.iter();
                for dy in 0..3 {
                    let start = (y + dy) * 10 + x;
                    let strip = src[start..start + 6].as_flattened();
                    for i in 0..3 * M {
                        let w = rows.next().unwrap();
                        for (cell, sum) in sums.iter_mut().enumerate() {
                            let a = strip[i + M * cell];
                            for j in 0..N {
                                sum[j] += a * w[j];
                            }
                        }
                    }
                }
                let at = (y + 1) * 10 + x + 1;
                for (out, sum) in dst[at..at + 4].iter_mut().zip(sums) {
                    for (z, v) in out.iter_mut().zip(sum) {
                        *z = (v + if residual { *z } else { 0.0 }).max(0.0);
                    }
                }
            }
        }
    }
}

// A channel-wise affine transform conditioned on the whole position.
// The projection is input-major, with gain and bias in consecutive rows.
struct Context<const C: usize> {
    weights: Vec<[[f32; C]; 2]>,
    offset: [[f32; C]; 2],
}

impl<const C: usize> Context<C> {
    fn read(input: &mut &[u8]) -> Result<Self, &'static str> {
        let mut pair = || Ok::<_, &'static str>([read_row(input)?, read_row(input)?]);
        Ok(Self {
            weights: (0..2 * C).map(|_| pair()).collect::<Result<_, _>>()?,
            offset: pair()?,
        })
    }

    fn apply(&self, grid: &mut Grid<C>) {
        let mut sum = [0.; C];
        let mut high = [0.0_f32; C];
        for row in grid.chunks_exact(10).skip(1).take(8) {
            for cell in &row[1..9] {
                for c in 0..C {
                    sum[c] += cell[c];
                    high[c] = high[c].max(cell[c]);
                }
            }
        }
        let stats = sum
            .iter()
            .map(|x| x / 64.)
            .chain(high.iter().map(|x| x / 4.));
        let [mut gain, mut bias] = self.offset;
        for (w, a) in self.weights.iter().zip(stats) {
            for c in 0..C {
                gain[c] += a * w[0][c];
                bias[c] += a * w[1][c];
            }
        }
        for g in &mut gain {
            *g = 1. + g.tanh();
        }
        // A learned bias must never be added to the zero padding.
        for row in grid.chunks_exact_mut(10).skip(1).take(8) {
            for cell in &mut row[1..9] {
                for c in 0..C {
                    cell[c] = bias[c] + gain[c] * cell[c];
                }
            }
        }
    }
}

/// Width-independent inference for a frozen network shared by CPU workers.
pub trait Predictor: Sync {
    fn predict(&self, board: &Board) -> Prediction;
}

/// Select the compiled width from the file header once. Each network keeps
/// its specialized kernels, and the caller can release the source bytes.
pub fn load_model(bytes: &[u8]) -> Result<Box<dyn Predictor>, &'static str> {
    match bytes.get(8..12) {
        Some([16, 0, 0, 0]) => Ok(Box::new(Network::<16>::load(bytes)?)),
        Some([24, 0, 0, 0]) => Ok(Box::new(Network::<24>::load(bytes)?)),
        Some([32, 0, 0, 0]) => Ok(Box::new(Network::<32>::load(bytes)?)),
        Some([48, 0, 0, 0]) => Ok(Box::new(Network::<48>::load(bytes)?)),
        Some(_) => Err("unsupported model width"),
        None => Err("short model"),
    }
}

impl<const C: usize> Predictor for Network<C> {
    fn predict(&self, board: &Board) -> Prediction {
        Network::predict(self, board)
    }
}

/// Fixed-width evaluator. Use [`load_model`] when loading an exported file.
pub struct Network<const C: usize> {
    stem: Layer<C>,
    blocks: Vec<(Layer<C>, Layer<C>)>,
    head: Layer<60>,
    context: Vec<Context<C>>,
}

pub struct Prediction {
    scores: [[f32; 60]; 64],
    pub value: f32,
}

impl Prediction {
    /// Unnormalized logit. Only call on legal actions for this position.
    pub fn logit(&self, action: Action) -> f32 {
        match action {
            Action::Shoot { to } => self.scores[usize::from(to.index())][2],
            Action::Move { from, to } => {
                let (x, y) = from.xy();
                let (u, v) = to.xy();
                let dx = u as i8 - x as i8;
                let dy = v as i8 - y as i8;
                let direction = (dy.signum() + 1) * 3 + dx.signum() + 1;
                let ray = (direction - i8::from(direction > 4)) as usize;
                let distance = dx.unsigned_abs().max(dy.unsigned_abs()) as usize;
                let row = &self.scores[usize::from(from.index())];
                row[0] + self.scores[usize::from(to.index())][1] + row[3 + 7 * ray + distance - 1]
            }
        }
    }
}

impl<const C: usize> Network<C> {
    pub fn load(mut bytes: &[u8]) -> Result<Self, &'static str> {
        let (header, tail) = bytes.split_first_chunk::<16>().ok_or("short model")?;
        bytes = tail;
        let (inputs, global) = match &header[..8] {
            b"CPAZNET1" => (8, false),
            b"CPAZNET2" => (16, false),
            b"CPAZNET3" => (8, true),
            b"CPAZNET4" => (16, true),
            _ => return Err("unknown model format"),
        };
        if header[8..12] != (C as u32).to_le_bytes() {
            return Err("incompatible model");
        }
        let count = u32::from_le_bytes(header[12..].try_into().unwrap());
        if count > 64 || C == 0 || (global && count == 0) {
            return Err("invalid model shape");
        }
        let stem = Layer::read(&mut bytes, 9 * inputs)?;
        let mut blocks = Vec::new();
        for _ in 0..count {
            blocks.push((
                Layer::read(&mut bytes, 9 * C)?,
                Layer::read(&mut bytes, 9 * C)?,
            ));
        }
        let head = Layer::read(&mut bytes, C)?;
        let mut context = Vec::new();
        if global {
            for _ in 0..count {
                context.push(Context::read(&mut bytes)?);
            }
        }
        if !bytes.is_empty() {
            return Err("trailing model data");
        }
        Ok(Self {
            stem,
            blocks,
            head,
            context,
        })
    }

    pub fn predict(&self, board: &Board) -> Prediction {
        let (us, them, walls, shooter) = board.planes();
        let free = !(us | them | walls);
        let shot = shooter.map_or(0, |s| s.bit());
        let phase = if shot == 0 { 0 } else { u64::MAX };
        if self.stem.weights.len() == 72 {
            return self.forward([
                us,
                them,
                walls,
                shot,
                phase,
                reach(us, free),
                reach(them, free),
                free,
            ]);
        }
        let queen = distance_map(us, them, free, true);
        let king = distance_map(us, them, free, false);
        self.forward([
            us,
            them,
            walls,
            shot,
            phase,
            queen.immediate[0],
            queen.immediate[1],
            free,
            king.immediate[0],
            king.immediate[1],
            queen.first[0],
            queen.first[1],
            king.first[0],
            king.first[1],
            queen.seen[0] & !queen.seen[1],
            queen.seen[1] & !queen.seen[0],
        ])
    }

    fn forward<const I: usize>(&self, masks: [u64; I]) -> Prediction {
        let mut input = [[0.0; I]; 100];
        for i in 0..64 {
            input[11 + 10 * (i / 8) + i % 8] = masks.map(|m| ((m >> i) & 1) as f32);
        }
        let mut state = [[0.0; C]; 100];
        let mut buffer = [[0.0; C]; 100];
        self.stem.apply(&input, &mut state, false);
        for (i, (first, second)) in self.blocks.iter().enumerate() {
            first.apply(&state, &mut buffer, false);
            if let Some(layer) = self.context.get(i) {
                layer.apply(&mut buffer);
            }
            second.apply(&buffer, &mut state, true);
        }
        let mut scores = [self.head.bias; 64];
        let mut total = 0.0;
        // Only our four queens can use the source and direction logits.
        // The shot policy and all other squares need just one destination
        // channel and the value channel. Keep the dense accumulation order.
        let shooting = masks[3] != 0;
        let destination = if shooting { 2 } else { 1 };
        for (i, out) in scores.iter_mut().enumerate() {
            let row = &state[11 + 10 * (i / 8) + i % 8];
            if !shooting && masks[0] & (1 << i) != 0 {
                for (&a, w) in row.iter().zip(&self.head.weights) {
                    for j in 0..60 {
                        out[j] += a * w[j];
                    }
                }
            } else {
                let (mut policy, mut value) = (out[destination], out[59]);
                for (&a, w) in row.iter().zip(&self.head.weights) {
                    policy += a * w[destination];
                    value += a * w[59];
                }
                out[destination] = policy;
                out[59] = value;
            }
            total += out[59];
        }
        Prediction {
            scores,
            value: (total / 128.0).tanh(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_kernel<const I: usize, const O: usize>() {
        let mut state = 12345u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 40) as f32 / (1 << 24) as f32 - 0.5
        };
        let weights: Vec<[f32; O]> = (0..9 * I)
            .map(|_| std::array::from_fn(|_| draw()))
            .collect();
        let layer = Layer::<O> {
            #[cfg(target_arch = "x86_64")]
            transformed: tiles::pack(&weights),
            weights,
            bias: std::array::from_fn(|_| draw()),
        };
        let input: Grid<I> = std::array::from_fn(|_| std::array::from_fn(|_| draw()));
        for residual in [false, true] {
            let mut a = [[0.25; O]; 100];
            let mut b = a;
            layer.portable(&input, &mut a, residual);
            layer.apply(&input, &mut b, residual);
            for (x, y) in a.as_flattened().iter().zip(b.as_flattened()) {
                let tolerance = if I == O && matches!(O, 32 | 48) {
                    1e-4
                } else {
                    1e-5
                };
                assert!((x - y).abs() < tolerance, "scalar {x}, accelerated {y}");
            }
        }
    }

    #[test]
    fn accelerated_convolutions_match_scalar_code() {
        check_kernel::<8, 16>();
        check_kernel::<24, 24>();
        check_kernel::<32, 32>();
        check_kernel::<8, 48>();
        check_kernel::<48, 48>();
    }

    #[test]
    fn global_context_pools_and_modifies_only_interior_squares() {
        let mut grid = [[0.; 2]; 100];
        grid[11][0] = 64.;
        grid[88][1] = 8.;
        let mut layer = Context {
            weights: vec![[[0.; 2]; 2]; 4],
            offset: [[0.; 2]; 2],
        };
        layer.weights[0][1][1] = 3.;
        layer.weights[3][1][0] = 2.;
        layer.offset[0][0] = 1.;
        layer.apply(&mut grid);
        assert_eq!(grid[11], [4. + 64. * (1. + 1_f32.tanh()), 3.]);
        assert_eq!(grid[88], [4., 11.]);
        for (i, cell) in grid.iter().enumerate() {
            if matches!(i % 10, 0 | 9) || matches!(i / 10, 0 | 9) {
                assert_eq!(*cell, [0., 0.]);
            }
        }
    }

    #[test]
    fn context_loader_requires_complete_finite_projections() {
        let mut bytes = b"CPAZNET3".to_vec();
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.resize(16 + 4 * (73 * 16 + 2 * 145 * 16 + 17 * 60), 0);
        assert!(Network::<16>::load(&bytes).is_err());
        bytes.resize(bytes.len() + 4 * 33 * 32, 0);
        assert!(Network::<16>::load(&bytes).is_ok());
        let last = bytes.len() - 4;
        bytes[last..].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(Network::<16>::load(&bytes).is_err());
    }

    #[test]
    fn exported_widths_load_and_reject_truncated_weights() {
        for width in [16u32, 24, 32, 48] {
            let mut bytes = b"CPAZNET1".to_vec();
            bytes.extend_from_slice(&width.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            let channels = width as usize;
            bytes.resize(16 + 4 * (73 * channels + (channels + 1) * 60), 0);
            let model = load_model(&bytes).unwrap();
            assert_eq!(model.predict(&Board::default()).value, 0.0);
            bytes.pop();
            assert!(load_model(&bytes).is_err());
        }
        assert!(load_model(b"CPAZNET1").is_err());
        assert!(load_model(b"CPAZNET1xxxx").is_err());
    }

    #[test]
    fn loader_checks_shapes_finite_parameters_and_trailing_data() {
        let mut bytes = b"CPAZNET1".to_vec();
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert!(Network::<16>::load(&bytes).is_err());
        bytes.resize(16 + 4 * (73 * 16 + 17 * 60), 0);
        let model = Network::<16>::load(&bytes).unwrap();
        assert_eq!(model.predict(&Board::default()).value, 0.0);
        assert!(Network::<24>::load(&bytes).is_err());
        bytes.push(0);
        assert!(Network::<16>::load(&bytes).is_err());
        bytes.pop();
        bytes[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Network::<16>::load(&bytes).is_err());
    }
}
