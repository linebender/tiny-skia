use tiny_skia::*;

fn crate_triangle() -> Pixmap {
    let mut paint = Paint::default();
    paint.set_color_rgba8(50, 127, 150, 200);
    paint.anti_alias = true;

    let mut pb = PathBuilder::new();
    pb.move_to(0.0, 20.0);
    pb.line_to(20.0, 20.0);
    pb.line_to(10.0, 0.0);
    pb.close();
    let path = pb.finish().unwrap();

    let mut pixmap = Pixmap::new(20, 20).unwrap();
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
    pixmap
}

#[test]
fn pad_nearest() {
    let triangle = crate_triangle();

    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(
        triangle.as_ref(),
        SpreadMode::Pad,
        FilterQuality::Nearest,
        1.0,
        Transform::identity(),
    );

    let path = PathBuilder::from_rect(Rect::from_ltrb(10.0, 10.0, 190.0, 190.0).unwrap());

    let mut pixmap = Pixmap::new(200, 200).unwrap();
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    let expected = Pixmap::load_png("tests/images/pattern/pad-nearest.png").unwrap();
    assert_eq!(pixmap, expected);
}

#[test]
fn repeat_nearest() {
    let triangle = crate_triangle();

    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(
        triangle.as_ref(),
        SpreadMode::Repeat,
        FilterQuality::Nearest,
        1.0,
        Transform::identity(),
    );

    let path = PathBuilder::from_rect(Rect::from_ltrb(10.0, 10.0, 190.0, 190.0).unwrap());

    let mut pixmap = Pixmap::new(200, 200).unwrap();
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    let expected = Pixmap::load_png("tests/images/pattern/repeat-nearest.png").unwrap();
    assert_eq!(pixmap, expected);
}

#[test]
fn reflect_nearest() {
    let triangle = crate_triangle();

    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(
        triangle.as_ref(),
        SpreadMode::Reflect,
        FilterQuality::Nearest,
        1.0,
        Transform::identity(),
    );

    let path = PathBuilder::from_rect(Rect::from_ltrb(10.0, 10.0, 190.0, 190.0).unwrap());

    let mut pixmap = Pixmap::new(200, 200).unwrap();
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    let expected = Pixmap::load_png("tests/images/pattern/reflect-nearest.png").unwrap();
    assert_eq!(pixmap, expected);
}

// We have to test tile mode for bilinear/bicubic separately,
// because they're using a different algorithm from nearest.
#[test]
fn pad_bicubic() {
    let triangle = crate_triangle();

    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(
        triangle.as_ref(),
        SpreadMode::Pad,
        FilterQuality::Bicubic,
        1.0,
        // Transform must be set, otherwise we will fallback to Nearest.
        Transform::from_row(1.1, 0.3, 0.0, 1.4, 0.0, 0.0),
    );

    let path = PathBuilder::from_rect(Rect::from_ltrb(10.0, 10.0, 190.0, 190.0).unwrap());

    let mut pixmap = Pixmap::new(200, 200).unwrap();
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    let expected = Pixmap::load_png("tests/images/pattern/pad-bicubic.png").unwrap();
    assert_eq!(pixmap, expected);
}

#[test]
fn repeat_bicubic() {
    let triangle = crate_triangle();

    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(
        triangle.as_ref(),
        SpreadMode::Repeat,
        FilterQuality::Bicubic,
        1.0,
        // Transform must be set, otherwise we will fallback to Nearest.
        Transform::from_row(1.1, 0.3, 0.0, 1.4, 0.0, 0.0),
    );

    let path = PathBuilder::from_rect(Rect::from_ltrb(10.0, 10.0, 190.0, 190.0).unwrap());

    let mut pixmap = Pixmap::new(200, 200).unwrap();
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    let expected = Pixmap::load_png("tests/images/pattern/repeat-bicubic.png").unwrap();
    assert_eq!(pixmap, expected);
}

#[test]
fn reflect_bicubic() {
    let triangle = crate_triangle();

    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(
        triangle.as_ref(),
        SpreadMode::Reflect,
        FilterQuality::Bicubic,
        1.0,
        // Transform must be set, otherwise we will fallback to Nearest.
        Transform::from_row(1.1, 0.3, 0.0, 1.4, 0.0, 0.0),
    );

    let path = PathBuilder::from_rect(Rect::from_ltrb(10.0, 10.0, 190.0, 190.0).unwrap());

    let mut pixmap = Pixmap::new(200, 200).unwrap();
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    let expected = Pixmap::load_png("tests/images/pattern/reflect-bicubic.png").unwrap();
    assert_eq!(pixmap, expected);
}

#[test]
fn filter_nearest_no_ts() {
    let triangle = crate_triangle();

    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(
        triangle.as_ref(),
        SpreadMode::Repeat,
        FilterQuality::Nearest,
        1.0,
        Transform::identity(),
    );

    let path = PathBuilder::from_rect(Rect::from_ltrb(10.0, 10.0, 190.0, 190.0).unwrap());

    let mut pixmap = Pixmap::new(200, 200).unwrap();
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    let expected = Pixmap::load_png("tests/images/pattern/filter-nearest-no-ts.png").unwrap();
    assert_eq!(pixmap, expected);
}

#[test]
fn filter_nearest() {
    let triangle = crate_triangle();

    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(
        triangle.as_ref(),
        SpreadMode::Repeat,
        FilterQuality::Nearest,
        1.0,
        Transform::from_row(1.5, 0.0, -0.4, -0.8, 5.0, 1.0),
    );

    let path = PathBuilder::from_rect(Rect::from_ltrb(10.0, 10.0, 190.0, 190.0).unwrap());

    let mut pixmap = Pixmap::new(200, 200).unwrap();
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    let expected = Pixmap::load_png("tests/images/pattern/filter-nearest.png").unwrap();
    assert_eq!(pixmap, expected);
}

#[test]
fn filter_bilinear() {
    let triangle = crate_triangle();

    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(
        triangle.as_ref(),
        SpreadMode::Repeat,
        FilterQuality::Bilinear,
        1.0,
        Transform::from_row(1.5, 0.0, -0.4, -0.8, 5.0, 1.0),
    );

    let path = PathBuilder::from_rect(Rect::from_ltrb(10.0, 10.0, 190.0, 190.0).unwrap());

    let mut pixmap = Pixmap::new(200, 200).unwrap();
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    let expected = Pixmap::load_png("tests/images/pattern/filter-bilinear.png").unwrap();
    assert_eq!(pixmap, expected);
}

#[test]
fn filter_bicubic() {
    let triangle = crate_triangle();

    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(
        triangle.as_ref(),
        SpreadMode::Repeat,
        FilterQuality::Bicubic,
        1.0,
        Transform::from_row(1.5, 0.0, -0.4, -0.8, 5.0, 1.0),
    );

    let path = PathBuilder::from_rect(Rect::from_ltrb(10.0, 10.0, 190.0, 190.0).unwrap());

    let mut pixmap = Pixmap::new(200, 200).unwrap();
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    let expected = Pixmap::load_png("tests/images/pattern/filter-bicubic.png").unwrap();
    assert_eq!(pixmap, expected);
}

/// A 1px black-and-white checkerboard: the worst case for minification,
/// since every 2x2 block averages to exactly mid-gray.
fn checkerboard(size: u32) -> Pixmap {
    let mut pixmap = Pixmap::new(size, size).unwrap();
    for y in 0..size {
        for x in 0..size {
            let v = if (x + y) % 2 == 0 { 255 } else { 0 };
            pixmap.pixels_mut()[(y * size + x) as usize] =
                PremultipliedColorU8::from_rgba(v, v, v, 255).unwrap();
        }
    }
    pixmap
}

fn draw_minified(src: &Pixmap, quality: FilterQuality, scale: f32, dest: (u32, u32), offset: (f32, f32)) -> Pixmap {
    let mut paint = Paint::default();
    paint.shader = Pattern::new(src.as_ref(), SpreadMode::Pad, quality, 1.0, Transform::identity());
    let rect = Rect::from_xywh(0.0, 0.0, src.width() as f32, src.height() as f32).unwrap();
    let ts = Transform::from_row(scale, 0.0, 0.0, scale, -offset.0, -offset.1);
    let mut pixmap = Pixmap::new(dest.0, dest.1).unwrap();
    pixmap.fill_rect(rect, &paint, ts, None);
    pixmap
}

#[test]
fn minified_bicubic_and_bilinear_average_the_source() {
    // Without mipmapping the sampler skips most source pixels and the
    // checkerboard aliases into black and white blotches.
    let src = checkerboard(256);
    for quality in [FilterQuality::Bilinear, FilterQuality::Bicubic] {
        for scale in [0.37, 0.23, 0.13] {
            let size = (256.0 * scale) as u32;
            let pixmap = draw_minified(&src, quality, scale, (size, size), (0.0, 0.0));
            // Skip the outer ring: its pixels are only partly covered. Unfiltered,
            // pixels come out black or white; filtered, they stay near mid-gray.
            for y in 1..size - 1 {
                for x in 1..size - 1 {
                    let p = pixmap.pixel(x, y).unwrap();
                    assert!(
                        (p.red() as i32 - 128).abs() <= 24 && p.alpha() == 255,
                        "{quality:?} at {scale}: pixel ({x}, {y}) is {p:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn minified_nearest_still_point_samples() {
    // `Nearest` is what `image-rendering: pixelated` maps to: it must not blur.
    let src = checkerboard(256);
    let pixmap = draw_minified(&src, FilterQuality::Nearest, 0.25, (64, 64), (0.0, 0.0));
    assert!(pixmap.pixels().iter().all(|p| p.red() == 0 || p.red() == 255));
}

#[test]
fn minified_level_is_the_same_when_cropped_to_the_destination() {
    // Only the visible part of the source is downscaled; that must not change
    // a single pixel compared with drawing into a destination that sees it all.
    let mut src = Pixmap::new(1001, 777).unwrap();
    for (i, p) in src.pixels_mut().iter_mut().enumerate() {
        let v = ((i as u64 * 7919) % 251) as u8;
        *p = PremultipliedColorU8::from_rgba(v / 2, v, v / 3, 255).unwrap();
    }
    let scale = 0.23;
    for quality in [FilterQuality::Bicubic, FilterQuality::Bilinear] {
    let full = draw_minified(&src, quality, scale, (231, 179), (0.0, 0.0));
    for (x, y) in [(0u32, 0u32), (37, 51), (170, 120), (200, 150)] {
        let window = draw_minified(&src, quality, scale, (31, 29), (x as f32, y as f32));
        for wy in 0..window.height() {
            for wx in 0..window.width() {
                // Stay clear of the image's own edge, which is anti-aliased.
                let (fx, fy) = (x + wx, y + wy);
                if fx + 2 < full.width() && fy + 2 < full.height() {
                    // Allow one step of float rounding from the different translation.
                    let (a, b) = (window.pixel(wx, wy).unwrap(), full.pixel(fx, fy).unwrap());
                    let close = |p: u8, q: u8| p.abs_diff(q) <= 1;
                    assert!(
                        close(a.red(), b.red())
                            && close(a.green(), b.green())
                            && close(a.blue(), b.blue())
                            && close(a.alpha(), b.alpha()),
                        "window ({x}, {y}) at ({wx}, {wy}): {a:?} vs {b:?}"
                    );
                }
            }
        }
    }
    }
}

#[test]
fn minified_repeat_keeps_the_tile_period() {
    // A one-column stripe in an odd-sized tile: halving cannot keep the period,
    // so it must not be mipmapped. An even-sized one can and must keep its brightness.
    for (size, expected) in [(33u32, Some(255.0 / 33.0)), (32, Some(255.0 / 32.0))] {
        let mut tile = Pixmap::new(size, size).unwrap();
        tile.fill(Color::BLACK);
        for y in 0..size {
            tile.pixels_mut()[(y * size) as usize] = PremultipliedColorU8::from_rgba(255, 255, 255, 255).unwrap();
        }
        let mut paint = Paint::default();
        paint.shader = Pattern::new(tile.as_ref(), SpreadMode::Repeat, FilterQuality::Bicubic, 1.0, Transform::identity());
        let rect = Rect::from_xywh(0.0, 0.0, size as f32 * 16.0, size as f32 * 2.0).unwrap();
        let mut pixmap = Pixmap::new(size * 2, size / 4).unwrap();
        pixmap.fill_rect(rect, &paint, Transform::from_scale(0.125, 0.125), None);

        let mean = pixmap.pixels().iter().map(|p| p.red() as f32).sum::<f32>() / pixmap.pixels().len() as f32;
        if let Some(expected) = expected {
            assert!((mean - expected).abs() < 1.0, "{size}px tile: mean {mean}, expected {expected}");
        }
    }
}

#[test]
fn minified_keeps_subpixel_position() {
    // At exactly half size the resampled level is drawn one pixel per device
    // pixel: a fractional offset must still move the image smoothly rather
    // than snap it to whole pixels.
    let mut src = Pixmap::new(64, 4).unwrap();
    for (i, p) in src.pixels_mut().iter_mut().enumerate() {
        if i % 64 >= 32 {
            *p = PremultipliedColorU8::from_rgba(255, 255, 255, 255).unwrap();
        }
    }
    let mut edge = Vec::new();
    for tx in [10.0, 10.25, 10.5, 10.75] {
        let mut paint = Paint::default();
        paint.shader = Pattern::new(
            src.as_ref(),
            SpreadMode::Pad,
            FilterQuality::Bicubic,
            1.0,
            Transform::identity(),
        );
        let mut pixmap = Pixmap::new(48, 2).unwrap();
        let rect = Rect::from_xywh(0.0, 0.0, 64.0, 4.0).unwrap();
        pixmap.fill_rect(rect, &paint, Transform::from_row(0.5, 0.0, 0.0, 0.5, tx, 0.0), None);
        edge.push(pixmap.pixel(26, 0).unwrap().red());
    }
    assert_eq!(edge[0], 255);
    assert!(edge[1] > edge[2] && edge[2] > edge[3], "{edge:?}");
    assert!((edge[2] as i32 - 128).abs() <= 8, "{edge:?}");
}

#[test]
fn minified_averages_in_the_paint_color_space() {
    // Half black, half white is 50% light: with a gamma of 2 that is encoded as
    // sqrt(0.5), not as the 50% a plain average of the encoded values gives.
    // 1024 makes a level large enough to be compressed through a table.
    for size in [256, 1024] {
        let src = checkerboard(size);
        let mut paint = Paint::default();
        paint.colorspace = ColorSpace::Gamma2;
        paint.shader = Pattern::new(
            src.as_ref(),
            SpreadMode::Pad,
            FilterQuality::Bilinear,
            1.0,
            Transform::identity(),
        );
        let mut pixmap = Pixmap::new(size / 4, size / 4).unwrap();
        let rect = Rect::from_xywh(0.0, 0.0, size as f32, size as f32).unwrap();
        pixmap.fill_rect(rect, &paint, Transform::from_scale(0.25, 0.25), None);
        let expected = (0.5f32.sqrt() * 255.0) as i32;
        for (x, y) in [(size / 8, size / 8), (size / 16, size / 5), (size / 6, size / 7)] {
            let p = pixmap.pixel(x, y).unwrap();
            assert!(
                (p.red() as i32 - expected).abs() <= 4,
                "{size}: {p:?} at ({x}, {y}), expected about {expected}"
            );
        }
    }
}

fn noise(width: u32, height: u32) -> Pixmap {
    let mut src = Pixmap::new(width, height).unwrap();
    for (i, p) in src.pixels_mut().iter_mut().enumerate() {
        let v = ((i as u64 * 7919) % 251) as u8;
        *p = PremultipliedColorU8::from_rgba(v / 2, v, v / 3, 255).unwrap();
    }
    src
}

/// Fills `dest` with `src` as a `spread` pattern, scaled by `scale` and moved
/// by `-offset`.
fn fill_spread(src: &Pixmap, spread: SpreadMode, scale: f32, dest: (u32, u32), offset: (f32, f32)) -> Pixmap {
    let mut paint = Paint::default();
    let ts = Transform::from_row(scale, 0.0, 0.0, scale, -offset.0, -offset.1);
    paint.shader = Pattern::new(src.as_ref(), spread, FilterQuality::Bicubic, 1.0, ts);
    let mut pixmap = Pixmap::new(dest.0, dest.1).unwrap();
    let rect = Rect::from_xywh(0.0, 0.0, dest.0 as f32, dest.1 as f32).unwrap();
    pixmap.fill_rect(rect, &paint, Transform::identity(), None);
    pixmap
}

/// Asserts that `window` matches `full` at `(x, y)`, to one step of float
/// rounding from the different translation.
fn assert_window(window: &Pixmap, full: &Pixmap, (x, y): (u32, u32)) {
    for wy in 0..window.height() {
        for wx in 0..window.width() {
            let (a, b) = (window.pixel(wx, wy).unwrap(), full.pixel(x + wx, y + wy).unwrap());
            let close = |p: u8, q: u8| p.abs_diff(q) <= 1;
            assert!(
                close(a.red(), b.red())
                    && close(a.green(), b.green())
                    && close(a.blue(), b.blue())
                    && close(a.alpha(), b.alpha()),
                "window ({x}, {y}) at ({wx}, {wy}): {a:?} vs {b:?}"
            );
        }
    }
}

#[test]
fn minified_repeat_and_reflect_are_the_same_when_cropped() {
    // A window smaller than a period gets a level cropped to it, including
    // across a seam and in mirrored periods; a large destination gets a whole
    // period. Both must draw the same pixels.
    let src = noise(301, 257);
    let scale = 0.23; // A period is about 69 x 59 device pixels.
    for spread in [SpreadMode::Repeat, SpreadMode::Reflect] {
        let full = fill_spread(&src, spread, scale, (300, 260), (0.0, 0.0));
        for (x, y) in [(5u32, 7u32), (55, 45), (60, 100), (130, 170), (200, 210)] {
            let window = fill_spread(&src, spread, scale, (31, 29), (x as f32, y as f32));
            assert_window(&window, &full, (x, y));
        }
    }
}

#[test]
fn minified_small_shape_matches_a_full_fill() {
    // A small path only resamples what is under it.
    let src = noise(1001, 777);
    let ts = Transform::from_row(0.23, 0.0, 0.0, 0.23, 0.0, 0.0);
    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(src.as_ref(), SpreadMode::Pad, FilterQuality::Bicubic, 1.0, ts);

    let mut full = Pixmap::new(231, 179).unwrap();
    full.fill_rect(Rect::from_xywh(0.0, 0.0, 231.0, 179.0).unwrap(), &paint, Transform::identity(), None);
    let mut shape = Pixmap::new(231, 179).unwrap();
    let path = PathBuilder::from_rect(Rect::from_xywh(97.0, 61.0, 12.0, 9.0).unwrap());
    shape.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    for y in 61..70 {
        for x in 97..109 {
            let (a, b) = (shape.pixel(x, y).unwrap(), full.pixel(x, y).unwrap());
            assert!(a.red().abs_diff(b.red()) <= 1 && a.green().abs_diff(b.green()) <= 1, "({x}, {y}): {a:?} vs {b:?}");
        }
    }
}

#[test]
fn minified_pattern_is_seamless_across_draw_tiles() {
    // Pixmaps over 8191 pixels are drawn in tiles; the level is made once for
    // the whole path and must line up across the tile border.
    let src = noise(1001, 97);
    let ts = Transform::from_row(0.23, 0.0, 0.0, 0.23, 8100.0, 0.0);
    let mut paint = Paint::default();
    paint.shader = Pattern::new(src.as_ref(), SpreadMode::Pad, FilterQuality::Bicubic, 1.0, ts);
    let path = PathBuilder::from_rect(Rect::from_xywh(8110.0, 2.0, 200.0, 18.0).unwrap());

    let mut tiled = Pixmap::new(8400, 24).unwrap();
    tiled.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

    // The same drawing, moved into a pixmap small enough not to be tiled.
    let mut small = Pixmap::new(300, 24).unwrap();
    let back = Transform::from_translate(-8100.0, 0.0);
    small.fill_path(&path, &paint, FillRule::Winding, back, None);

    let window = small.clone_rect(IntRect::from_xywh(0, 0, 300, 24).unwrap()).unwrap();
    assert_window(&window, &tiled, (8100, 0));
}

#[test]
fn minified_extreme_scales_do_not_panic() {
    let src = noise(64, 64);
    for scale in [1e-6, 1e-20, 1e20] {
        for spread in [SpreadMode::Pad, SpreadMode::Repeat, SpreadMode::Reflect] {
            fill_spread(&src, spread, scale, (16, 16), (3.0, -5.0));
        }
    }
}

#[test]
fn minified_pattern_on_a_transformed_hairline() {
    // Hairlines take their own path through the painter: the level must be made
    // for the transformed path and drawn where a plain fill would draw it.
    let src = noise(1001, 777);
    let mut paint = Paint::default();
    paint.anti_alias = false;
    paint.shader = Pattern::new(
        src.as_ref(),
        SpreadMode::Pad,
        FilterQuality::Bicubic,
        1.0,
        Transform::from_scale(0.115, 0.115),
    );
    let ts = Transform::from_row(2.0, 0.0, 0.0, 2.0, 3.0, 1.0);

    let mut full = Pixmap::new(231, 179).unwrap();
    let rect = Rect::from_xywh(-2.0, -1.0, 116.0, 90.0).unwrap();
    full.fill_rect(rect, &paint, ts, None);

    let mut line = Pixmap::new(231, 179).unwrap();
    let mut pb = PathBuilder::new();
    pb.move_to(10.0, 30.25);
    pb.line_to(100.0, 30.25);
    let path = pb.finish().unwrap();
    let stroke = Stroke { width: 0.0, ..Stroke::default() };
    line.stroke_path(&path, &paint, &stroke, ts, None);

    let mut drawn = 0;
    for x in 0..231 {
        for y in 0..179 {
            let a = line.pixel(x, y).unwrap();
            if a.alpha() == 0 {
                continue;
            }
            drawn += 1;
            let b = full.pixel(x, y).unwrap();
            assert!(
                a.red().abs_diff(b.red()) <= 1 && a.green().abs_diff(b.green()) <= 1,
                "({x}, {y}): {a:?} vs {b:?}"
            );
        }
    }
    assert!(drawn > 150, "only {drawn} pixels drawn");
}
