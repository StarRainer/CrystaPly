//! Single-position and batched inference for residual networks with an HWIO export.
//! The game defines the input masks, file signature and policy projection.
use std::cell::Cell;
use std::convert::TryInto;

type Grid<const C: usize> = [[f32; C]; 100];
const BATCH: usize = 16;

thread_local! {
    // Take ownership during evaluation so even a nested callback can borrow
    // its own workspace. The frozen model stays independent of the worker.
    static WORKSPACE: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

/// One independent leaf in a native inference batch. Preserve the board
/// and action order when filling the value and logits.
pub struct PolicyRow<'a, P: super::Game> {
    pub board: &'a P,
    pub actions: Vec<(P::Action, f32)>,
    pub value: f32,
}

// Winograd F(4x4,3x3), Lavin & Gray, eq. 15, https://arxiv.org/abs/1509.09308.
// Four 6x6 tiles cover the padded 8x8 field, each yielding 4x4 outputs.
#[cfg(target_arch = "x86_64")]
mod tiles {
    use super::{BATCH, Grid};
    use std::arch::x86_64::*;
    use std::cell::Cell;

    type Tiles<const C: usize> = [[f32; C]; 4];
    type Transform<const C: usize> = [Tiles<C>; 36];
    type TileBuffer<const C: usize> = [[[f32; C]; 6]; 6];
    // Each transform coordinate holds four channel vectors. The 6x6 tile
    // buffer occupies nine such slots before or after the transform.
    const TILE_SLOTS: usize = 6 * 6 / 4;
    const NARROW_SLOTS: usize = 36 + TILE_SLOTS;
    thread_local! {
        static SINGLE: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
    }
    // One transform per board and one saved coordinate across the batch.
    pub const SCRATCH_ROWS: usize = BATCH * (36 + 1) * 4;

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
        if !matches!(N, 32 | 48 | 128)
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

    #[inline(always)]
    fn transform<const M: usize>(src: &Grid<M>, xform: &mut Transform<M>, tmp: &mut TileBuffer<M>) {
        for (tile, offset) in [0, 4, 40, 44].iter().copied().enumerate() {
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
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn multiply<const N: usize>(
        src: &Tiles<N>,
        dst: &mut Tiles<N>,
        block: usize,
        weights: &[[f32; 16]],
    ) {
        let mut acc = [[_mm256_setzero_ps(); 2]; 4];
        for (i, w) in weights.iter().enumerate() {
            // SAFETY: loads fit two consecutive vectors in a 16-lane row.
            let (lo, hi) = unsafe {
                (
                    _mm256_loadu_ps(w.as_ptr()),
                    _mm256_loadu_ps(w.as_ptr().add(8)),
                )
            };
            for j in 0..4 {
                let a = _mm256_set1_ps(src[j][i]);
                acc[j][0] = _mm256_fmadd_ps(a, lo, acc[j][0]);
                acc[j][1] = _mm256_fmadd_ps(a, hi, acc[j][1]);
            }
        }
        assert!(block < N / 16);
        for (slot, v) in dst.iter_mut().zip(acc.iter()) {
            // SAFETY: the blocks partition each pixel into 16-lane groups.
            unsafe {
                let p = slot.as_mut_ptr().add(block * 16);
                _mm256_storeu_ps(p, v[0]);
                _mm256_storeu_ps(p.add(8), v[1]);
            }
        }
    }

    #[inline(always)]
    fn inverse<const N: usize>(
        prod: &Transform<N>,
        dst: &mut Grid<N>,
        bias: &[f32; N],
        residual: bool,
        tmp: &mut TileBuffer<N>,
    ) {
        for (tile, offset) in [11, 15, 51, 55].iter().copied().enumerate() {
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

    fn tile_buffer<const N: usize>(slots: &mut [Tiles<N>]) -> &mut TileBuffer<N> {
        let rows = slots.as_flattened_mut().as_chunks_mut::<6>().0;
        rows.first_chunk_mut().unwrap()
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn convolve<const N: usize>(
        src: &Grid<N>,
        dst: &mut Grid<N>,
        weights: &[[f32; 16]],
        bias: &[f32; N],
        residual: bool,
    ) {
        assert!(matches!(N, 32 | 48 | 128) && weights.len() == 36 * (N / 16) * N);
        let mut stack;
        let mut scratch = Vec::new();
        let work = if N == 128 {
            // Keep the wide products and inputs in separate 36-slot stack regions.
            stack = [[[0.; N]; 4]; 2 * 36];
            stack.as_mut_slice()
        } else {
            let size = NARROW_SLOTS * 4 * N;
            scratch = SINGLE.take();
            if scratch.len() < size {
                drop(scratch);
                scratch = vec![0.; size];
            }
            // A 32-channel layer may inherit a 48-channel buffer.
            let rows = scratch[..size].as_chunks_mut::<N>().0;
            rows.as_chunks_mut::<4>().0
        };
        // The last 36 slots hold inputs and the first 36 hold products.
        // Where they overlap, product t replaces an already consumed input.
        // Each transform borrows its tile buffer from the unused end.
        let (tmp, inputs) = work.split_last_chunk_mut::<36>().unwrap();
        let input_start = tmp.len();
        transform(src, inputs, tile_buffer(tmp));
        for t in 0..36 {
            let (products, inputs) = work.split_at_mut(t + input_start);
            let input = &inputs[0];
            let product = &mut products[t];
            for block in 0..N / 16 {
                let begin = (t * (N / 16) + block) * N;
                multiply(input, product, block, &weights[begin..begin + N]);
            }
        }
        let (products, tmp) = work.split_first_chunk_mut::<36>().unwrap();
        inverse(products, dst, bias, residual, tile_buffer(tmp));
        if N != 128 {
            SINGLE.set(scratch);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn convolve_batch<const C: usize>(
        src: &[Grid<C>],
        dst: &mut [Grid<C>],
        weights: &[[f32; 16]],
        bias: &[f32; C],
        residual: bool,
        scratch: &mut [[f32; C]],
    ) {
        assert!(C == 128 && src.len() == BATCH && dst.len() == BATCH);
        assert_eq!(scratch.len(), SCRATCH_ROWS);
        let (saved, work) = scratch.as_chunks_mut::<4>().0.split_at_mut(BATCH);
        let (transforms, remainder) = work.as_chunks_mut::<36>();
        debug_assert!(remainder.is_empty() && transforms.len() == BATCH);
        let mut tmp = [[[0.; C]; 6]; 6];
        for (grid, data) in src.iter().zip(transforms.iter_mut()) {
            transform(grid, data, &mut tmp);
        }
        for t in 0..36 {
            // Each 8 KiB weight block serves all boards in succession. Save
            // the inputs before overwriting this coordinate with its products.
            for (input, data) in saved.iter_mut().zip(transforms.iter()) {
                *input = data[t];
            }
            for block in 0..C / 16 {
                let begin = (t * (C / 16) + block) * C;
                let rows = &weights[begin..begin + C];
                for (input, data) in saved.iter().zip(transforms.iter_mut()) {
                    multiply(input, &mut data[t], block, rows);
                }
            }
        }
        for (data, grid) in transforms.iter().zip(dst) {
            inverse(data, grid, bias, residual, &mut tmp);
        }
    }

    #[cfg(test)]
    fn check_single_scratch<const N: usize>() {
        // A distinct bottom-right tap per channel exposes swapped lanes.
        // Multiples of 16 give integer weights at the interpolation nodes.
        let mut weights = vec![[0.; N]; 9 * N];
        let taps = std::array::from_fn(|c| 16. * (c + 1) as f32);
        weights[8 * N] = taps;
        let layer = super::Layer {
            transformed: pack(&weights),
            weights: Vec::new(),
            bias: [1.; N],
        };
        let mut input = [[0.; N]; 100];
        for (i, row) in input.iter_mut().enumerate() {
            row[0] = (i % 7) as f32;
        }
        let mut output = [[0.; N]; 100];
        // A wide convolution must leave the entire narrow buffer untouched.
        let size = if N == 128 { 0 } else { NARROW_SLOTS * 4 * N };
        for residual in [false, true] {
            let mut scratch = SINGLE.take();
            let len = scratch.len();
            let ptr = scratch.as_ptr();
            scratch.fill(f32::NAN);
            SINGLE.set(scratch);
            layer.apply(&input, &mut output, residual);
            let reused = SINGLE.take();
            assert_eq!(reused.len(), len.max(size));
            if len >= size {
                assert_eq!(ptr, reused.as_ptr());
            }
            let (active, spare) = reused.split_at(size);
            assert!(active.iter().all(|x| x.is_finite()));
            assert!(spare.iter().all(|x| x.is_nan()));
            SINGLE.set(reused);
            for (i, row) in output.iter().enumerate() {
                let border = matches!(i / 10, 0 | 9) || matches!(i % 10, 0 | 9);
                let expected = if border {
                    [0.; N]
                } else {
                    let factor = if residual { 2. } else { 1. };
                    taps.map(|w| factor * (1. + w * input[i + 11][0]))
                };
                assert_eq!(*row, expected);
            }
        }
    }

    #[test]
    fn single_convolutions_reuse_scratch_across_widths() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        SINGLE.set(Vec::new());
        check_single_scratch::<32>();
        check_single_scratch::<48>();
        check_single_scratch::<128>();
        check_single_scratch::<32>();
        let scratch = SINGLE.take();
        assert_eq!(scratch.len(), 45 * 4 * 48);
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
            transformed: Vec::new(),
            weights,
            bias: read_row(input)?,
        })
    }

    fn read_residual(input: &mut &[u8]) -> Result<Self, &'static str> {
        let layer = Self::read(input, 9 * N)?;
        #[cfg(target_arch = "x86_64")]
        {
            let transformed = tiles::pack(&layer.weights);
            if !transformed.is_empty() {
                // Residual layers always have M == N. The selected kernel only
                // reads packed weights, so release the original 3x3 kernels.
                return Ok(Self {
                    transformed,
                    weights: Vec::new(),
                    bias: layer.bias,
                });
            }
        }
        Ok(layer)
    }

    fn apply<const M: usize>(&self, src: &Grid<M>, dst: &mut Grid<N>, residual: bool) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: feature detection guards the direct and transformed kernels.
            unsafe {
                if M == N && !self.transformed.is_empty() {
                    let src = src.as_flattened().as_chunks::<N>().0.first_chunk().unwrap();
                    return tiles::convolve(src, dst, &self.transformed, &self.bias, residual);
                }
                if N == 24 {
                    return self.vectorized::<M, 3>(src, dst, residual);
                }
                if matches!(N, 16 | 32 | 48 | 128) {
                    return self.vectorized::<M, 2>(src, dst, residual);
                }
            }
        }
        self.portable(src, dst, residual);
    }

    fn apply_batch(
        &self,
        src: &[Grid<N>],
        dst: &mut [Grid<N>],
        residual: bool,
        _scratch: &mut [[f32; N]],
    ) {
        #[cfg(target_arch = "x86_64")]
        if N == 128 && src.len() == BATCH && !self.transformed.is_empty() {
            // SAFETY: pack creates transformed weights only on AVX2+FMA CPUs.
            return unsafe {
                tiles::convolve_batch(src, dst, &self.transformed, &self.bias, residual, _scratch)
            };
        }
        for (input, output) in src.iter().zip(dst) {
            self.apply(input, output, residual);
        }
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

    fn apply<const SIDE: usize>(&self, grid: &mut Grid<C>) {
        let mut sum = [0.; C];
        let mut high = [0.0_f32; C];
        for row in grid.chunks_exact(10).skip(1).take(SIDE) {
            for cell in &row[1..=SIDE] {
                for c in 0..C {
                    sum[c] += cell[c];
                    high[c] = high[c].max(cell[c]);
                }
            }
        }
        let stats = sum
            .iter()
            .map(|x| x / (SIDE * SIDE) as f32)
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
        for row in grid.chunks_exact_mut(10).skip(1).take(SIDE) {
            for cell in &mut row[1..=SIDE] {
                for c in 0..C {
                    cell[c] = bias[c] + gain[c] * cell[c];
                }
            }
        }
    }
}

// The optimized kernels always write an 8x8 interior. Reset the extra
// row and column after *each* convolution so no activation leaks back in.
fn clear_padding<const SIDE: usize, const C: usize>(grid: &mut Grid<C>) {
    if SIDE == 7 {
        for i in 1..=8 {
            grid[10 * i + 8] = [0.; C];
            grid[80 + i] = [0.; C];
        }
    }
}

/// Select the compiled channel count once when reading the file header.
/// Each game validates its own signature and input layout in `load_width`.
pub trait LoadModel: Sized {
    fn load_width<const C: usize>(bytes: &[u8]) -> Result<Self, &'static str>;

    fn from_weights(bytes: &[u8]) -> Result<Self, &'static str> {
        match bytes.get(8..12) {
            Some([16, 0, 0, 0]) => Self::load_width::<16>(bytes),
            Some([24, 0, 0, 0]) => Self::load_width::<24>(bytes),
            Some([32, 0, 0, 0]) => Self::load_width::<32>(bytes),
            Some([48, 0, 0, 0]) => Self::load_width::<48>(bytes),
            Some([128, 0, 0, 0]) => Self::load_width::<128>(bytes),
            Some(_) => Err("unsupported model width"),
            None => Err("short model"),
        }
    }
}

/// The final output channel contributes to value on every square.
#[derive(Clone, Copy)]
pub enum Projection {
    /// Project all policy channels.
    All,
    /// Only the given policy channel is used on this square.
    Single(usize),
    /// No legal action uses policy logits on this square.
    ValueOnly,
}

/// Frozen residual blocks and a pointwise linear head.
pub struct Residual<const C: usize, const OUT: usize> {
    stem: Layer<C>,
    blocks: Vec<(Layer<C>, Layer<C>)>,
    head: Layer<OUT>,
    context: Vec<Context<C>>,
}

impl<const C: usize, const OUT: usize> Residual<C, OUT> {
    /// The caller must verify the eight-byte game signature first.
    pub fn load(bytes: &[u8], inputs: usize, global: bool) -> Result<Self, &'static str> {
        let (header, mut bytes) = bytes.split_first_chunk::<16>().ok_or("short model")?;
        if header[8..12] != (C as u32).to_le_bytes() {
            return Err("incompatible model");
        }
        let count = u32::from_le_bytes(header[12..].try_into().unwrap());
        if count > 64 || C == 0 || OUT == 0 || !matches!(inputs, 8 | 16) || (global && count == 0) {
            return Err("invalid model shape");
        }
        let stem = Layer::read(&mut bytes, 9 * inputs)?;
        let mut blocks = Vec::new();
        for _ in 0..count {
            blocks.push((
                Layer::read_residual(&mut bytes)?,
                Layer::read_residual(&mut bytes)?,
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

    pub fn inputs(&self) -> usize {
        self.stem.weights.len() / 9
    }

    /// Fill the requested policy logits and return the signed expectation.
    /// Only read the chosen channels. Skipped channels retain the layer bias.
    pub fn predict<const SIDE: usize, const I: usize>(
        &self,
        masks: [u64; I],
        scores: &mut [[f32; OUT]],
        project: impl Fn(usize) -> Projection,
    ) -> f32 {
        let mut state = [[0.; C]; 100];
        self.run_one::<SIDE, I>(masks, &mut state);
        self.project::<SIDE>(&state, scores, project)
    }

    fn project<const SIDE: usize>(
        &self,
        state: &Grid<C>,
        scores: &mut [[f32; OUT]],
        project: impl Fn(usize) -> Projection,
    ) -> f32 {
        assert_eq!(scores.len(), SIDE * SIDE);
        let last = OUT - 1;
        let mut total = 0.;
        let weights = &self.head.weights;
        for (i, score) in scores.iter_mut().enumerate() {
            let row = &state[11 + 10 * (i / SIDE) + i % SIDE];
            let mut out = self.head.bias;
            match project(i) {
                Projection::All => {
                    for (&a, w) in row.iter().zip(weights) {
                        for j in 0..OUT {
                            out[j] += a * w[j];
                        }
                    }
                }
                Projection::Single(channel) => {
                    assert!(channel < last);
                    let (mut policy, mut value) = (out[channel], out[last]);
                    for (&a, w) in row.iter().zip(weights) {
                        policy += a * w[channel];
                        value += a * w[last];
                    }
                    out[channel] = policy;
                    out[last] = value;
                }
                Projection::ValueOnly => {
                    for (&a, w) in row.iter().zip(weights) {
                        out[last] += a * w[last];
                    }
                }
            }
            total += out[last];
            *score = out;
        }
        // Map the mean win logit z to 2 * sigmoid(z) - 1.
        (total / (2 * SIDE * SIDE) as f32).tanh()
    }

    /// Evaluate bit planes in row-major order. The game may project just
    /// the output channels used on a particular square.
    pub fn forward<const SIDE: usize, const I: usize>(
        &self,
        masks: [u64; I],
        mut project: impl FnMut(usize, &[f32; C], &[[f32; OUT]], [f32; OUT]),
    ) {
        let mut state = [[0.; C]; 100];
        self.run_one::<SIDE, I>(masks, &mut state);
        for i in 0..SIDE * SIDE {
            let cell = &state[11 + 10 * (i / SIDE) + i % SIDE];
            project(i, cell, &self.head.weights, self.head.bias);
        }
    }

    fn run_one<const SIDE: usize, const I: usize>(&self, masks: [u64; I], state: &mut Grid<C>) {
        self.run_layers::<SIDE, I>(
            &[masks],
            std::slice::from_mut(state),
            &mut [[[0.; C]; 100]],
            &mut [],
        );
    }

    /// Use the same filters on independent leaves before fetching the next
    /// layer. Narrow networks already fit in cache and keep the serial path.
    pub fn predict_batch<const SIDE: usize, const I: usize, P: super::Game>(
        &self,
        rows: &mut [PolicyRow<'_, P>],
        features: impl Fn(&P) -> [u64; I],
        projection: impl Fn(&[u64; I], usize) -> Projection,
        logit: impl Fn(&[[f32; OUT]], P::Action) -> f32,
    ) {
        let count = rows.len().min(BATCH);
        let mut scores = [[0.; OUT]; 64];
        let scores = &mut scores[..SIDE * SIDE];
        if C != 128 || count < 2 {
            for row in rows {
                let masks = features(row.board);
                row.value = self.predict::<SIDE, I>(masks, scores, |i| projection(&masks, i));
                for (action, score) in &mut row.actions {
                    *score = logit(scores, *action);
                }
            }
            return;
        }
        // The first write to each grid overwrites its entire interior. The
        // outer border stays zero, even when the next call uses fewer boards.
        let grid_rows = 2 * count * 100;
        #[cfg(not(target_arch = "x86_64"))]
        let size = grid_rows;
        #[cfg(target_arch = "x86_64")]
        let size = if count == BATCH
            && self
                .blocks
                .first()
                .is_some_and(|(layer, _)| !layer.transformed.is_empty())
        {
            grid_rows + tiles::SCRATCH_ROWS
        } else {
            grid_rows
        };
        let mut workspace = WORKSPACE.take();
        if workspace.len() < size * C {
            workspace = vec![0.; size * C];
        }
        let (grids, scratch) = workspace[..size * C]
            .as_chunks_mut::<C>()
            .0
            .split_at_mut(grid_rows);
        let (states, buffers) = grids.as_chunks_mut::<100>().0.split_at_mut(count);
        let mut inputs = [[0; I]; BATCH];
        for chunk in rows.chunks_mut(count) {
            let inputs = &mut inputs[..chunk.len()];
            for (input, row) in inputs.iter_mut().zip(chunk.iter()) {
                *input = features(row.board);
            }
            self.run_layers::<SIDE, I>(inputs, states, buffers, scratch);
            for ((row, masks), state) in chunk.iter_mut().zip(inputs).zip(states.iter()) {
                row.value = self.project::<SIDE>(state, scores, |i| projection(masks, i));
                for (action, score) in &mut row.actions {
                    *score = logit(scores, *action);
                }
            }
        }
        WORKSPACE.set(workspace);
    }

    fn run_layers<const SIDE: usize, const I: usize>(
        &self,
        inputs: &[[u64; I]],
        states: &mut [Grid<C>],
        buffers: &mut [Grid<C>],
        scratch: &mut [[f32; C]],
    ) {
        assert!(matches!(SIDE, 7 | 8));
        assert_eq!(self.inputs(), I);
        let states = &mut states[..inputs.len()];
        let buffers = &mut buffers[..inputs.len()];
        let mut input = [[0.; I]; 100];
        for (state, masks) in states.iter_mut().zip(inputs) {
            for i in 0..SIDE * SIDE {
                input[11 + 10 * (i / SIDE) + i % SIDE] = masks.map(|m| ((m >> i) & 1) as f32);
            }
            self.stem.apply(&input, state, false);
            clear_padding::<SIDE, C>(state);
        }
        for (i, (first, second)) in self.blocks.iter().enumerate() {
            first.apply_batch(states, buffers, false, scratch);
            for buffer in buffers.iter_mut() {
                clear_padding::<SIDE, C>(buffer);
                if let Some(layer) = self.context.get(i) {
                    layer.apply::<SIDE>(buffer);
                }
            }
            second.apply_batch(buffers, states, true, scratch);
            for state in states.iter_mut() {
                clear_padding::<SIDE, C>(state);
            }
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
                let tolerance = if I == O && matches!(O, 32 | 48 | 128) {
                    1e-4
                } else {
                    1e-5
                };
                assert!((x - y).abs() < tolerance, "scalar {x}, accelerated {y}");
            }
        }
    }

    #[test]
    fn residual_layers_keep_one_representation() {
        let data = vec![0u8; 4 * 128 * (9 * 128 + 1)];
        let layer = Layer::<128>::read_residual(&mut &data[..]).unwrap();
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            assert_eq!(layer.transformed.len(), 36 * 128 * 128 / 16);
            assert_eq!(layer.weights.capacity(), 0);
            return;
        }
        assert_eq!(layer.weights.len(), 9 * 128);
    }

    #[test]
    fn accelerated_convolutions_match_scalar_code() {
        check_kernel::<8, 16>();
        check_kernel::<24, 24>();
        check_kernel::<32, 32>();
        check_kernel::<8, 48>();
        check_kernel::<48, 48>();
        check_kernel::<8, 128>();
        check_kernel::<16, 128>();
        check_kernel::<128, 128>();
    }

    #[test]
    fn sparse_policy_channels_preserve_dense_logits_and_value() {
        let mut bytes = b"testhead".to_vec();
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        for i in 0..(73 * 16 + 17 * 4) {
            bytes.extend_from_slice(&((i % 23) as f32 / 128.).to_le_bytes());
        }
        let model = Residual::<16, 4>::load(&bytes, 8, false).unwrap();
        let input = [u64::MAX; 8];
        let mut dense = [[0.; 4]; 49];
        let mut sparse = dense;
        let full_value = model.predict::<7, 8>(input, &mut dense, |_| Projection::All);
        let sparse_value = model.predict::<7, 8>(input, &mut sparse, |i| match i % 3 {
            0 => Projection::All,
            1 => Projection::Single(2),
            _ => Projection::ValueOnly,
        });
        assert_eq!(full_value, sparse_value);
        for (i, (actual, expected)) in sparse.iter().zip(dense).enumerate() {
            assert_eq!(actual[3], expected[3]);
            match i % 3 {
                0 => assert_eq!(*actual, expected),
                1 => assert_eq!(actual[2], expected[2]),
                _ => assert_eq!(actual[..3], model.head.bias[..3]),
            }
        }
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
        layer.apply::<8>(&mut grid);
        assert_eq!(grid[11], [4. + 64. * (1. + 1_f32.tanh()), 3.]);
        assert_eq!(grid[88], [4., 11.]);
        for (i, cell) in grid.iter().enumerate() {
            if matches!(i % 10, 0 | 9) || matches!(i / 10, 0 | 9) {
                assert_eq!(*cell, [0., 0.]);
            }
        }
    }
}
