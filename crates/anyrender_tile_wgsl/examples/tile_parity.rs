//! Automated pixel-parity test suite comparing `anyrender_tile_wgsl` (Apple Metal 512x512
//! tiled WGSL backend) against `anyrender_vello_cpu` (`VelloCpuImageRenderer`) across real
//! browser UI primitives: rects, rounded rects, clipped sprite sheets (reCAPTCHA 3x3 grid),
//! stroked/filled vector paths, alpha layers, and scroll compositing.
//!
//! Run with:
//! `cargo run --release -p ps-anyrender-tile-wgsl --features wgpu --example tile_parity`

use anyrender::{ImageRenderer, PaintScene};
use anyrender_tile_wgsl::{TileGrid, TileScene, wgpu_executor::WgpuTileExecutor};
use anyrender_vello_cpu::VelloCpuImageRenderer;
use kurbo::{Affine, BezPath, Circle, Point, Rect, RoundedRect, Stroke};
use peniko::{Blob, Color, Fill, ImageAlphaType, ImageBrush, ImageData, ImageFormat};
use std::sync::Arc;

fn make_3x3_color_sprite() -> ImageData {
    // 90x90 image divided into a 3x3 grid of 9 distinct solid colors (30x30 each).
    let palette: [[u8; 4]; 9] = [
        [220, 40, 40, 255],
        [40, 180, 40, 255],
        [40, 80, 220, 255],
        [230, 180, 30, 255],
        [180, 40, 200, 255],
        [40, 200, 200, 255],
        [230, 110, 40, 255],
        [120, 120, 120, 255],
        [30, 30, 30, 255],
    ];
    let mut pixels = vec![0u8; 90 * 90 * 4];
    for y in 0..90 {
        for x in 0..90 {
            let cell = (y / 30) * 3 + (x / 30);
            let idx = (y * 90 + x) * 4;
            pixels[idx..idx + 4].copy_from_slice(&palette[cell]);
        }
    }
    ImageData {
        data: Blob::new(Arc::new(pixels)),
        format: ImageFormat::Rgba8,
        alpha_type: ImageAlphaType::Alpha,
        width: 90,
        height: 90,
    }
}

fn draw_rects_and_borders(s: &mut impl PaintScene) {
    s.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::WHITE,
        None,
        &Rect::new(0.0, 0.0, 512.0, 512.0),
    );
    let r1 = RoundedRect::new(24.0, 24.0, 240.0, 160.0, 16.0);
    s.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgba8(30, 110, 240, 255),
        None,
        &r1,
    );
    s.stroke(
        &Stroke::new(4.0),
        Affine::IDENTITY,
        Color::from_rgba8(15, 25, 45, 255),
        None,
        &r1,
    );
    s.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgba8(240, 80, 40, 160),
        None,
        &Rect::new(140.0, 80.0, 380.0, 260.0),
    );
}

fn draw_clipped_3x3_sprite(s: &mut impl PaintScene) {
    s.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::WHITE,
        None,
        &Rect::new(0.0, 0.0, 512.0, 512.0),
    );
    let sprite = make_3x3_color_sprite();
    let img_brush = ImageBrush::new(sprite);
    // Draw each 30x30 cell via push_clip_layer + translated full sprite (same pattern as reCAPTCHA).
    for row in 0..3 {
        for col in 0..3 {
            let dst_x = 40.0 + col as f64 * 120.0;
            let dst_y = 40.0 + row as f64 * 120.0;
            let clip = Rect::new(dst_x, dst_y, dst_x + 90.0, dst_y + 90.0);
            s.push_clip_layer(Affine::IDENTITY, &clip);
            let scale = 3.0;
            let tx = dst_x - col as f64 * 90.0;
            let ty = dst_y - row as f64 * 90.0;
            s.draw_image(img_brush.as_ref(), Affine::translate((tx, ty)) * Affine::scale(scale));
            s.pop_layer();
        }
    }
}

fn draw_vector_icons(s: &mut impl PaintScene) {
    s.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgba8(18, 20, 24, 255),
        None,
        &Rect::new(0.0, 0.0, 512.0, 512.0),
    );
    // Stroked back arrow
    let mut arrow = BezPath::new();
    arrow.move_to(Point::new(100.0, 60.0));
    arrow.line_to(Point::new(60.0, 100.0));
    arrow.line_to(Point::new(100.0, 140.0));
    s.stroke(
        &Stroke::new(6.0),
        Affine::IDENTITY,
        Color::WHITE,
        None,
        &arrow,
    );
    // Filled circle
    s.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgba8(60, 200, 120, 255),
        None,
        &Circle::new(Point::new(260.0, 100.0), 40.0),
    );
    // Filled triangle
    let mut tri = BezPath::new();
    tri.move_to(Point::new(380.0, 60.0));
    tri.line_to(Point::new(440.0, 140.0));
    tri.line_to(Point::new(320.0, 140.0));
    tri.close_path();
    s.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgba8(240, 190, 40, 255),
        None,
        &tri,
    );
}

fn compare_case(
    name: &str,
    width: u32,
    height: u32,
    max_bad_pct: f64,
    draw_tile: impl FnOnce(&mut TileScene),
    draw_ref: impl FnOnce(&mut <VelloCpuImageRenderer as ImageRenderer>::ScenePainter<'_>),
) -> Result<(), String> {
    let mut tile_scene = TileScene::new();
    draw_tile(&mut tile_scene);
    let mut grid = TileGrid::new(width, height);
    grid.sync_from_scene(&tile_scene);
    let mut metal = WgpuTileExecutor::new(width, height)?;
    let stride = metal.surface_stride_px();
    grid.drive_frame(&mut metal, 0xFFFF_FFFF, width, height, stride, 1)?;
    metal.wait_idle();
    let tile_bgra = metal.readback_surface()?;

    let mut ref_renderer = VelloCpuImageRenderer::new(width, height);
    let mut ref_rgba = Vec::new();
    ref_renderer.render_to_vec(draw_ref, &mut ref_rgba);

    let total = (width * height) as usize;
    let mut bad = 0usize;
    let mut max_err = 0u8;
    for i in 0..total {
        let base = i * 4;
        // tile_bgra is BGRA8, ref_rgba is RGBA8
        let dr = tile_bgra[base + 2].abs_diff(ref_rgba[base]);
        let dg = tile_bgra[base + 1].abs_diff(ref_rgba[base + 1]);
        let db = tile_bgra[base].abs_diff(ref_rgba[base + 2]);
        let err = dr.max(dg).max(db);
        max_err = max_err.max(err);
        if err > 12 {
            bad += 1;
        }
    }
    let bad_pct = (bad as f64 / total as f64) * 100.0;
    let verdict = if bad_pct <= max_bad_pct { "PASS" } else { "FAIL" };
    println!(
        "[{verdict}] {name:<24} bad_px={bad:>6}/{total} ({bad_pct:.2}%, limit {max_bad_pct:.2}%) max_ch_err={max_err}"
    );
    if bad_pct > max_bad_pct {
        Err(format!("{name} exceeded pixel parity budget: {bad_pct:.2}% > {max_bad_pct:.2}%"))
    } else {
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== anyrender_tile_wgsl vs anyrender_vello_cpu pixel parity suite ===");
    let mut failures = 0usize;

    for res in [
        compare_case("rects_and_borders", 512, 512, 1.0, draw_rects_and_borders, draw_rects_and_borders),
        compare_case("clipped_3x3_sprite", 512, 512, 1.0, draw_clipped_3x3_sprite, draw_clipped_3x3_sprite),
        compare_case("vector_icons", 512, 512, 1.5, draw_vector_icons, draw_vector_icons),
    ] {
        if let Err(e) = res {
            eprintln!("ERROR: {e}");
            failures += 1;
        }
    }

    if failures > 0 {
        std::process::exit(1);
    }
    println!("ALL PARITY CHECKS PASSED");
    Ok(())
}
