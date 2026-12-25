//! Single-position inference for the 8x8 Amazons policy and value network.
//! Convolution weights include frozen batch normalization and are stored HWIO.
use crate::evaluation::{distance_map, reach};
use crate::{Action, Board, Square};
use std::convert::TryInto;

type Grid<const C: usize> = [[f32; C]; 100];

struct Layer<const N: usize> {
    weights: Vec<[f32; N]>,
    bias: [f32; N],
}

impl<const N: usize> Layer<N> {
    fn read(input: &mut &[u8], count: usize) -> Result<Self, &'static str> {
        let mut row = || {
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
        };
        let weights = (0..count).map(|_| row()).collect::<Result<_, _>>()?;
        Ok(Self {
            weights,
            bias: row()?,
        })
    }

    fn apply<const M: usize>(&self, src: &Grid<M>, dst: &mut Grid<N>, residual: bool) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: feature detection guards both specializations.
            unsafe {
                if N == 24 {
                    return self.vectorized::<M, 3>(src, dst, residual);
                }
                if N == 16 || N == 32 {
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

pub struct Network<const C: usize> {
    stem: Layer<C>,
    blocks: Vec<(Layer<C>, Layer<C>)>,
    head: Layer<60>,
}

pub struct Prediction {
    scores: [[f32; 60]; 64],
    pub value: f32,
}

fn index(s: Square) -> usize {
    let (x, y) = s.xy();
    (8 * y + x) as usize
}

impl Prediction {
    /// Unnormalized logit. Only call on legal actions for this position.
    pub fn logit(&self, action: Action) -> f32 {
        match action {
            Action::Shoot { to } => self.scores[index(to)][2],
            Action::Move { from, to } => {
                let (x, y) = from.xy();
                let (u, v) = to.xy();
                let dx = u as i8 - x as i8;
                let dy = v as i8 - y as i8;
                let direction = (dy.signum() + 1) * 3 + dx.signum() + 1;
                let ray = (direction - i8::from(direction > 4)) as usize;
                let distance = dx.unsigned_abs().max(dy.unsigned_abs()) as usize;
                let row = &self.scores[index(from)];
                row[0] + self.scores[index(to)][1] + row[3 + 7 * ray + distance - 1]
            }
        }
    }
}

impl<const C: usize> Network<C> {
    pub fn load(mut bytes: &[u8]) -> Result<Self, &'static str> {
        let (header, tail) = bytes.split_first_chunk::<16>().ok_or("short model")?;
        bytes = tail;
        let inputs = match &header[..8] {
            b"CPAZNET1" => 8,
            b"CPAZNET2" => 16,
            _ => return Err("unknown model format"),
        };
        if header[8..12] != (C as u32).to_le_bytes() {
            return Err("incompatible model");
        }
        let count = u32::from_le_bytes(header[12..].try_into().unwrap());
        if count > 64 || C == 0 {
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
        if !bytes.is_empty() {
            return Err("trailing model data");
        }
        Ok(Self { stem, blocks, head })
    }

    pub fn predict(&self, board: &Board) -> Prediction {
        let (us, them, walls, shooter) = board.planes();
        let free = !(us | them | walls);
        let shot = shooter.map_or(0, |s| 1u64 << index(s));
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
        for (first, second) in &self.blocks {
            first.apply(&state, &mut buffer, false);
            second.apply(&buffer, &mut state, true);
        }
        let mut scores = [self.head.bias; 64];
        let mut total = 0.0;
        for (i, out) in scores.iter_mut().enumerate() {
            let row = &state[11 + 10 * (i / 8) + i % 8];
            for (&a, w) in row.iter().zip(&self.head.weights) {
                for j in 0..60 {
                    out[j] += a * w[j];
                }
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
        let layer = Layer::<O> {
            weights: (0..9 * I)
                .map(|_| std::array::from_fn(|_| draw()))
                .collect(),
            bias: std::array::from_fn(|_| draw()),
        };
        let input: Grid<I> = std::array::from_fn(|_| std::array::from_fn(|_| draw()));
        for residual in [false, true] {
            let mut a = [[0.25; O]; 100];
            let mut b = a;
            layer.portable(&input, &mut a, residual);
            layer.apply(&input, &mut b, residual);
            for (x, y) in a.as_flattened().iter().zip(b.as_flattened()) {
                assert!((x - y).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn accelerated_convolutions_match_scalar_code() {
        check_kernel::<8, 16>();
        check_kernel::<24, 24>();
        check_kernel::<32, 32>();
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
