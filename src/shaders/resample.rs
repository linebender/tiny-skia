// Copyright 2026 the Tiny Skia Authors
//
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

//! Area-average resampling of minified patterns.
//!
//! The pattern samplers only read the few source pixels around each sample
//! point, so a pixmap drawn much smaller than its size skips most of its pixels
//! and aliases. Before sampling such a pattern, its pixmap is resampled until
//! the sampler is left with `SAMPLER_MINIFICATION`: each axis of length `len`
//! is split into `n` equal spans and every level pixel is the exact area
//! average of its span.
//!
//! Up to that minification patterns are drawn as they always were: box
//! filtering close to one source pixel per device pixel would only blur them.
//! Past it the level shrinks continuously with the scale, so zooming out does
//! not jump between levels.
//!
//! Only the level pixels that can be sampled inside the region being drawn are
//! made, whatever the spread mode, so the cost follows the drawn area rather
//! than the size of the source.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use tiny_skia_path::NormalizedF32;

use crate::{
    ColorSpace, Pixmap, PixmapRef, Point, PremultipliedColorU8, Rect, SpreadMode, Transform,
};

#[cfg(all(not(feature = "std"), feature = "no-std-float"))]
use tiny_skia_path::NoStdFloat;

/// The most minification the samplers handle themselves. Bilinear and bicubic
/// filtering read enough neighbors to draw a pixmap at half its size cleanly.
const SAMPLER_MINIFICATION: f32 = 2.0;

/// Level pixels kept on each side of the ones under the drawn region: the
/// bicubic sampler reads two on either side of a sample point, and one more
/// covers rounding.
const MARGIN: f32 = 3.0;

/// Resamples `pixmap`, drawn with `transform` and `spread`, for a sampler that
/// minifies it.
///
/// `region` is the device-space area that can be drawn: only the level pixels
/// sampled there are made. `cs` is the paint's color space; averaging happens
/// in its linear space.
///
/// Returns `None` when no axis is minified past `SAMPLER_MINIFICATION`.
/// Otherwise returns the level and the transform to draw it with, which keeps
/// the spread mode working: inside `region` the sampler never wraps around a
/// cropped level.
pub(crate) fn minify(
    pixmap: PixmapRef,
    transform: Transform,
    spread: SpreadMode,
    cs: ColorSpace,
    region: Rect,
) -> Option<(Pixmap, Transform)> {
    // Maps device pixels to source pixels: its columns say how many source
    // pixels one device pixel spans along each source axis.
    let inv = transform.invert()?;
    let footprint_x = (inv.sx * inv.sx + inv.kx * inv.kx).sqrt();
    let footprint_y = (inv.ky * inv.ky + inv.sy * inv.sy).sqrt();

    let x = Axis::new(pixmap.width(), footprint_x, spread);
    let y = Axis::new(pixmap.height(), footprint_y, spread);
    if x.is_identity() && y.is_identity() {
        return None;
    }

    let mut pts = [
        Point::from_xy(region.left(), region.top()),
        Point::from_xy(region.right(), region.top()),
        Point::from_xy(region.left(), region.bottom()),
        Point::from_xy(region.right(), region.bottom()),
    ];
    inv.map_points(&mut pts);
    let bounds = |f: fn(&Point) -> f32| {
        let (lo, hi) = pts
            .iter()
            .map(f)
            .fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
        // `min` and `max` skip NaN; all NaN leaves the range inverted.
        if lo <= hi {
            (lo, hi)
        } else {
            (f32::NEG_INFINITY, f32::INFINITY)
        }
    };
    let cols = x.level_range(bounds(|p| p.x));
    let rows = y.level_range(bounds(|p| p.y));

    let level = resample(pixmap, &x, cols.clone(), &y, rows.clone(), cs)?;
    let transform = transform
        .pre_scale(x.pitch, y.pitch)
        .pre_translate(cols.start as f32, rows.start as f32);
    Some((level, transform))
}

/// One axis of the resampling: `len` source pixels split into `n` spans of
/// `pitch` source pixels each.
///
/// Level pixels are numbered along the infinite, spread axis: level pixel `u`
/// covers source positions `u * pitch..(u + 1) * pitch` before spreading, and
/// `tile(u)` is the span of the source it shows.
struct Axis {
    len: u32,
    n: u32,
    pitch: f32,
    spread: SpreadMode,
}

impl Axis {
    fn new(len: u32, footprint: f32, spread: SpreadMode) -> Self {
        let n = if footprint.is_nan() || footprint <= SAMPLER_MINIFICATION {
            len
        } else {
            // A float-to-int cast saturates, and an infinite footprint gives 0.
            let n = len as f32 * SAMPLER_MINIFICATION / footprint;
            (n.round() as u32).clamp(1, len)
        };
        Axis {
            len,
            n,
            pitch: len as f32 / n as f32,
            spread,
        }
    }

    fn is_identity(&self) -> bool {
        self.n == self.len
    }

    /// The level pixels needed for source positions `lo..hi`.
    ///
    /// A `Pad` level is cropped to the source, but always keeps a pixel: past
    /// the edge the sampler clamps to it. A repeating level is cropped only when
    /// the range is shorter than a period, so the sampler never wraps inside
    /// it; otherwise it is one whole period.
    fn level_range(&self, (lo, hi): (f32, f32)) -> Range<i64> {
        let n = i64::from(self.n);
        let start = (lo / self.pitch - MARGIN).floor();
        let end = (hi / self.pitch + MARGIN).ceil();
        match self.spread {
            SpreadMode::Pad => {
                // A float-to-int cast saturates, and NaN gives 0.
                let start = (start as i64).clamp(0, n - 1);
                let end = (end as i64).clamp(start + 1, n);
                start..end
            }
            SpreadMode::Repeat | SpreadMode::Reflect => {
                if end - start < n as f32 {
                    start as i64..end as i64
                } else {
                    0..n
                }
            }
        }
    }

    /// The span of the source shown by level pixel `u`.
    fn tile(&self, u: i64) -> u32 {
        let n = i64::from(self.n);
        let t = match self.spread {
            SpreadMode::Pad => u.clamp(0, n - 1),
            SpreadMode::Repeat => u.rem_euclid(n),
            SpreadMode::Reflect => {
                let r = u.rem_euclid(n);
                if u.div_euclid(n) % 2 == 0 {
                    r
                } else {
                    n - 1 - r
                }
            }
        };
        t as u32
    }

    /// Calls `f(source index, weight)` for every source pixel of span `i`,
    /// with weights summing to one. The last span ends exactly at `len`.
    fn taps(&self, i: u32, mut f: impl FnMut(usize, f32)) {
        if self.is_identity() {
            f(i as usize, 1.0);
            return;
        }
        let start = i as f32 * self.pitch;
        let end = if i + 1 == self.n {
            self.len as f32
        } else {
            (i + 1) as f32 * self.pitch
        };
        let inv_width = 1.0 / (end - start);
        let first = start.floor() as usize;
        let last = (end.ceil() as usize).min(self.len as usize);
        for s in first..last {
            let covered = end.min(s as f32 + 1.0) - start.max(s as f32);
            if covered > 0.0 {
                f(s, covered * inv_width);
            }
        }
    }
}

/// The taps of a range of level pixels along one axis, computed once.
///
/// Source pixels are counted from `base`, the first one any tap reads, and
/// `extent` of them are read: buffers only need to be that wide.
struct Taps {
    base: usize,
    extent: usize,
    /// For each level pixel: its first source pixel, where its weights start in
    /// `weights`, and how many there are.
    spans: Vec<(usize, usize, usize)>,
    weights: Vec<f32>,
    /// The same taps, `count` for every level pixel starting at `first`, with
    /// zero weights added: the averaging loop then has a fixed length.
    first: Vec<usize>,
    count: usize,
    padded: Vec<f32>,
}

impl Taps {
    fn new(axis: &Axis, range: Range<i64>) -> Self {
        let mut spans = Vec::with_capacity((range.end - range.start) as usize);
        let mut weights = Vec::new();
        for u in range {
            let (start, mut first) = (weights.len(), usize::MAX);
            axis.taps(axis.tile(u), |s, w| {
                first = first.min(s);
                weights.push(w);
            });
            spans.push((first, start, weights.len() - start));
        }

        let count = spans.iter().map(|s| s.2).max().unwrap_or(1);
        let mut padded_first = Vec::with_capacity(spans.len());
        let mut padded = vec![0.0; spans.len() * count];
        for (i, &(first, start, n)) in spans.iter().enumerate() {
            // Taps past the end move the window back; their weights stay zero.
            let window = first.min((axis.len as usize).saturating_sub(count));
            padded_first.push(window);
            let at = i * count + first - window;
            padded[at..at + n].copy_from_slice(&weights[start..start + n]);
        }

        let base = padded_first.iter().copied().min().unwrap_or(0);
        let end = padded_first.iter().map(|f| f + count).max().unwrap_or(0);
        for f in &mut padded_first {
            *f -= base;
        }
        for span in &mut spans {
            span.0 -= base;
        }

        Taps {
            base,
            extent: end - base,
            spans,
            weights,
            first: padded_first,
            count,
            padded,
        }
    }

    /// The source pixels the taps read, from `base`, as sorted, disjoint ranges.
    fn source_ranges(&self) -> Vec<Range<usize>> {
        let mut ranges: Vec<Range<usize>> = self
            .spans
            .iter()
            .map(|&(first, _, count)| first..first + count)
            .collect();
        ranges.sort_unstable_by_key(|r| r.start);
        let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
        for r in ranges {
            match merged.last_mut() {
                Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
                _ => merged.push(r),
            }
        }
        merged
    }
}

/// Area-averages level pixels `cols` x `rows` from `src`.
///
/// Source rows are first summed into one row with their vertical weights, then
/// the summed row is averaged horizontally: every source pixel in use is read
/// and converted once per level row it falls in, and the horizontal taps run
/// once per level row. Pixels are averaged as linear, premultiplied colors.
fn resample(
    src: PixmapRef,
    x: &Axis,
    cols: Range<i64>,
    y: &Axis,
    rows: Range<i64>,
    cs: ColorSpace,
) -> Option<Pixmap> {
    let width = (cols.end - cols.start) as usize;
    let mut level = Pixmap::new(width as u32, (rows.end - rows.start) as u32)?;

    let x_taps = Taps::new(x, cols);
    let used = x_taps.source_ranges();
    let stride = src.width() as usize;
    let pixels = src.pixels();
    let expand = Expand::new(cs, level.width() as usize * level.height() as usize);

    // The source rows of one level row, summed with their weights, from
    // `x_taps.base` on.
    let mut v_row = vec![[0.0f32; 4]; x_taps.extent];

    for (out_y, u) in rows.enumerate() {
        for r in &used {
            v_row[r.clone()].fill([0.0; 4]);
        }
        y.taps(y.tile(u), |sy, wy| {
            let row = &pixels[sy * stride + x_taps.base..][..x_taps.extent];
            for r in &used {
                expand.accumulate(&row[r.clone()], &mut v_row[r.clone()], wy);
            }
        });

        let out = &mut level.pixels_mut()[out_y * width..][..width];
        match expand {
            Expand::Linear => horizontal(&v_row, &x_taps, out, compress_linear),
            Expand::Table(ref t) => horizontal(&v_row, &x_taps, out, |p| t.compress(p)),
        }
    }

    Some(level)
}

/// Averages `v_row` horizontally into `out`, converting with `compress`.
fn horizontal(
    v_row: &[[f32; 4]],
    taps: &Taps,
    out: &mut [PremultipliedColorU8],
    compress: impl Fn([f32; 4]) -> PremultipliedColorU8,
) {
    match taps.count {
        1 => horizontal_k::<1>(v_row, taps, out, compress),
        2 => horizontal_k::<2>(v_row, taps, out, compress),
        3 => horizontal_k::<3>(v_row, taps, out, compress),
        4 => horizontal_k::<4>(v_row, taps, out, compress),
        5 => horizontal_k::<5>(v_row, taps, out, compress),
        6 => horizontal_k::<6>(v_row, taps, out, compress),
        _ => {
            for (dst, &(first, start, count)) in out.iter_mut().zip(&taps.spans) {
                let mut sum = [0.0f32; 4];
                let px = v_row[first..first + count]
                    .iter()
                    .zip(&taps.weights[start..start + count]);
                for (p, &w) in px {
                    for c in 0..4 {
                        sum[c] += p[c] * w;
                    }
                }
                *dst = compress(sum);
            }
        }
    }
}

/// `horizontal` with taps of length `K`, which the compiler unrolls.
fn horizontal_k<const K: usize>(
    v_row: &[[f32; 4]],
    taps: &Taps,
    out: &mut [PremultipliedColorU8],
    compress: impl Fn([f32; 4]) -> PremultipliedColorU8,
) {
    for (i, (dst, &first)) in out.iter_mut().zip(&taps.first).enumerate() {
        let px: &[[f32; 4]; K] = v_row[first..first + K].try_into().unwrap();
        let w: &[f32; K] = taps.padded[i * K..i * K + K].try_into().unwrap();
        let mut sum = [0.0f32; 4];
        for k in 0..K {
            for c in 0..4 {
                sum[c] += px[k][c] * w[k];
            }
        }
        *dst = compress(sum);
    }
}

/// Converts an averaged `Linear` color back to a pixel.
#[inline]
fn compress_linear(p: [f32; 4]) -> PremultipliedColorU8 {
    // Float-to-int casts saturate, and clamping the color channels to the
    // alpha keeps the result premultiplied.
    let a = (p[3] + 0.5) as u8;
    let channel = |c: f32| ((c + 0.5) as u8).min(a);
    PremultipliedColorU8::from_rgba_unchecked(channel(p[0]), channel(p[1]), channel(p[2]), a)
}

/// Converts pixels between their color space and linear premultiplied floats.
enum Expand {
    /// `Linear` pixels are averaged as they are, in `0..=255`.
    Linear,
    /// Other color spaces are demultiplied, expanded and premultiplied again,
    /// in `0..=1`.
    Table(Box<Tables>),
}

/// The conversions of a color space other than `Linear`.
struct Tables {
    cs: ColorSpace,
    /// The linear value of each 8-bit encoded channel.
    expand: [f32; 256],
    /// `255 / a` for each alpha `a`.
    recip: [f32; 256],
    /// The 8-bit encoding of `i / COMPRESS_STEPS`, for large levels: it costs
    /// less than compressing every channel.
    compress: Option<Vec<u8>>,
}

/// The resolution of `Tables::compress`. Near zero, one encoded step of sRGB
/// spans about 20 entries, and of `Gamma2` one or more.
const COMPRESS_STEPS: usize = 1 << 16;

impl Expand {
    /// `level_pixels` is the size of the level, to decide whether a table for
    /// compressing pays off.
    fn new(cs: ColorSpace, level_pixels: usize) -> Self {
        if cs == ColorSpace::Linear {
            return Expand::Linear;
        }
        let mut expand = [0.0; 256];
        let mut recip = [0.0; 256];
        for v in 0..256 {
            expand[v] = cs
                .expand_channel(NormalizedF32::new_clamped(v as f32 / 255.0))
                .get();
            recip[v] = if v == 0 { 0.0 } else { 255.0 / v as f32 };
        }
        let compress = (level_pixels * 3 > COMPRESS_STEPS * 2).then(|| {
            (0..=COMPRESS_STEPS)
                .map(|i| encode(cs, i as f32 / COMPRESS_STEPS as f32))
                .collect()
        });
        Expand::Table(Box::new(Tables {
            cs,
            expand,
            recip,
            compress,
        }))
    }

    /// Adds `row`, converted and weighted by `w`, to `acc`.
    fn accumulate(&self, row: &[PremultipliedColorU8], acc: &mut [[f32; 4]], w: f32) {
        match self {
            Expand::Linear => {
                for (a, p) in acc.iter_mut().zip(row) {
                    let p = [p.red(), p.green(), p.blue(), p.alpha()];
                    for c in 0..4 {
                        a[c] += p[c] as f32 * w;
                    }
                }
            }
            Expand::Table(t) => {
                for (a, p) in acc.iter_mut().zip(row) {
                    let alpha = p.alpha();
                    let rgb = [p.red(), p.green(), p.blue()];
                    if alpha == 255 {
                        for c in 0..3 {
                            a[c] += t.expand[rgb[c] as usize] * w;
                        }
                        a[3] += w;
                    } else if alpha != 0 {
                        let r = t.recip[alpha as usize];
                        let wa = alpha as f32 * (1.0 / 255.0) * w;
                        for c in 0..3 {
                            let demultiplied = (rgb[c] as f32 * r + 0.5) as usize;
                            a[c] += t.expand[demultiplied.min(255)] * wa;
                        }
                        a[3] += wa;
                    }
                }
            }
        }
    }
}

impl Tables {
    /// Converts an averaged linear color back to a pixel.
    fn compress(&self, p: [f32; 4]) -> PremultipliedColorU8 {
        let alpha = p[3].clamp(0.0, 1.0);
        if alpha <= 0.0 {
            return PremultipliedColorU8::TRANSPARENT;
        }
        let a = (alpha * 255.0 + 0.5) as u8;
        let inv_alpha = 1.0 / alpha;
        let channel = |c: f32| {
            let c = (c * inv_alpha).clamp(0.0, 1.0);
            let encoded = match self.compress {
                Some(ref table) => table[(c * COMPRESS_STEPS as f32 + 0.5) as usize],
                None => encode(self.cs, c),
            };
            // Premultiply, rounding, without exceeding the alpha.
            ((encoded as u32 * a as u32 + 127) / 255) as u8
        };
        PremultipliedColorU8::from_rgba_unchecked(channel(p[0]), channel(p[1]), channel(p[2]), a)
    }
}

/// The 8-bit encoding of a linear channel value `c` in `cs`.
fn encode(cs: ColorSpace, c: f32) -> u8 {
    let c = cs.compress_channel(NormalizedF32::new_clamped(c)).get();
    (c * 255.0 + 0.5) as u8
}
