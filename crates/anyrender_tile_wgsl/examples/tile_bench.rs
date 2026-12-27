//! Side-by-side benchmark and Apple Metal instruction-capture harness for `anyrender_tile_wgsl`.
//!
//! Run with:
//! `cargo run --release -p ps-anyrender-tile-wgsl --features wgpu --example tile_bench`

use anyrender::filters::{Filter, FilterEffect};
use anyrender::PaintScene;
use anyrender_tile_wgsl::{
    TILE_BACKDROP_BLUR_WGSL, TILE_PRESENT_WGSL, TILE_RASTER_WGSL, TileGrid, TileScene,
    cpu_ref::{CpuRefExecutor, diff_bgra8},
    metal_shim::capture_metal_compute_binary,
    wgpu_executor::WgpuTileExecutor,
};
use kurbo::{Affine, Rect, RoundedRect, Stroke};
use peniko::{BlendMode, Color, Fill};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn build_demo_scene(card_count: usize, dirty_offset: f64) -> TileScene {
    let mut scene = TileScene::new();
    // Top header bar
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgba8(24, 28, 36, 255),
        None,
        &Rect::new(0.0, 0.0, 2560.0, 96.0),
    );
    // Page cards across multiple 512x512 tiles
    for i in 0..card_count {
        let col = (i % 4) as f64;
        let row = (i / 4) as f64;
        let x = 32.0 + col * 620.0 + if i == 0 { dirty_offset } else { 0.0 };
        let y = 128.0 + row * 240.0;
        let card = RoundedRect::new(x, y, x + 580.0, y + 200.0, 16.0);
        scene.draw_box_shadow(
            Affine::IDENTITY,
            Rect::new(x, y + 6.0, x + 580.0, y + 206.0),
            Color::from_rgba8(0, 0, 0, 48),
            16.0,
            12.0,
        );
        scene.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::from_rgba8(255, 255, 255, 255),
            None,
            &card,
        );
        scene.stroke(
            &Stroke::new(2.0),
            Affine::IDENTITY,
            Color::from_rgba8(210, 218, 230, 255),
            None,
            &card,
        );
        // Accent pill inside card
        let pill = RoundedRect::new(x + 24.0, y + 24.0, x + 180.0, y + 60.0, 12.0);
        scene.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::from_rgba8(56, 132, 244, 255),
            None,
            &pill,
        );
    }
    // Frosted glass overlay panel (backdrop-filter: blur(8px) + translucent tint + crisp border)
    let glass = RoundedRect::new(160.0, 180.0, 960.0, 620.0, 24.0);
    let blur = Arc::new(Filter::single(FilterEffect::blur(8.0)));
    scene.push_layer(BlendMode::default(), 1.0, Affine::IDENTITY, &glass, None, Some(blur));
    scene.fill(
        Fill::NonZero,
        Affine::IDENTITY,
        Color::from_rgba8(255, 255, 255, 110),
        None,
        &glass,
    );
    scene.stroke(
        &Stroke::new(2.0),
        Affine::IDENTITY,
        Color::from_rgba8(255, 255, 255, 200),
        None,
        &glass,
    );
    scene.pop_layer();
    scene
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let width = 2560u32;
    let height = 1440u32;
    let clear_bgra = 0xFFFF_FFFFu32; // opaque white in BGRA8

    println!("=== anyrender_tile_wgsl side-by-side benchmark ({width}x{height} HiDPI) ===");

    // 1. Capture Apple Metal compiled Apple9/G16 binaries via MTLBinaryArchive shim
    for (name, wgsl) in [
        ("tile_raster", TILE_RASTER_WGSL),
        ("tile_present", TILE_PRESENT_WGSL),
        ("tile_backdrop_blur", TILE_BACKDROP_BLUR_WGSL),
    ] {
        let out_path = format!("/tmp/{name}.metallib.bin");
        match capture_metal_compute_binary(wgsl, "main", Path::new(&out_path)) {
            Ok(rep) => {
                println!(
                    "[metal-shim] {name}: MSL={} bytes, MTLBinaryArchive={} bytes -> {out_path} (Mach-O headers={}, MTLB headers={})",
                    rep.msl_source.len(),
                    rep.archive_bytes,
                    rep.macho_offsets.len(),
                    rep.mtlb_offsets.len()
                );
            }
            Err(e) => println!("[metal-shim] {name} capture skipped/error: {e}"),
        }
    }

    // 2. Initialize Apple Metal (wgpu) executor and CPU reference executor
    let t_init = Instant::now();
    let mut metal = WgpuTileExecutor::new(width, height)?;
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
    println!("[metal] adapter={} init={init_ms:.2} ms", metal.adapter_name());

    let mut cpu = CpuRefExecutor::new(width, height);
    let scene = build_demo_scene(48, 0.0);

    // 3. Cold frame (all visible 512x512 tiles rasterized + presented)
    let mut grid_metal = TileGrid::new(width, height);
    grid_metal.sync_from_scene(&scene);
    let t0 = Instant::now();
    let cold_stats = grid_metal.drive_frame(&mut metal, clear_bgra, width, height, width, 1)?;
    metal.wait_idle();
    let metal_cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut grid_cpu = TileGrid::new(width, height);
    grid_cpu.sync_from_scene(&scene);
    let t_cpu = Instant::now();
    let _ = grid_cpu.drive_frame(&mut cpu, clear_bgra, width, height, width, 1);
    let cpu_cold_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

    let metal_bytes = metal.readback_surface()?;
    let cpu_bytes = cpu.surface_bytes();
    let diff = diff_bgra8(&metal_bytes, &cpu_bytes);
    println!(
        "[cold]   metal={metal_cold_ms:.2} ms, cpu_ref={cpu_cold_ms:.2} ms | tiles raster={} present={} cached={} | diff: {}/{} px (max_ch_err={})",
        cold_stats.rasterized_tiles,
        cold_stats.presented_tiles,
        cold_stats.cached_tiles,
        diff.mismatched_pixels,
        diff.total_pixels,
        diff.max_channel_diff
    );

    // 4. Steady-state scroll (0 dirty tiles, only tile_present runs)
    let mut scroll_total_ms = 0.0;
    let scroll_iters = 20;
    let mut last_scroll_stats = cold_stats;
    for i in 1..=scroll_iters {
        grid_metal.set_scroll(0, i * 16);
        let t = Instant::now();
        last_scroll_stats =
            grid_metal.drive_frame(&mut metal, clear_bgra, width, height, width, 1)?;
        metal.wait_idle();
        scroll_total_ms += t.elapsed().as_secs_f64() * 1000.0;
    }
    println!(
        "[scroll] avg={:.2} ms over {scroll_iters} frames | last raster={} present={} cached={}",
        scroll_total_ms / scroll_iters as f64,
        last_scroll_stats.rasterized_tiles,
        last_scroll_stats.presented_tiles,
        last_scroll_stats.cached_tiles
    );

    // 5. Single dirty-tile update (mutate card 0 only)
    let scene_dirty = build_demo_scene(48, 8.0);
    grid_metal.set_scroll(0, 0);
    grid_metal.sync_from_scene(&scene_dirty);
    let t_dirty = Instant::now();
    let dirty_stats = grid_metal.drive_frame(&mut metal, clear_bgra, width, height, width, 1)?;
    metal.wait_idle();
    let dirty_ms = t_dirty.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[dirty]  metal={dirty_ms:.2} ms | raster={} present={} cached={} (tile_bufs={} = {} MiB)",
        dirty_stats.rasterized_tiles,
        dirty_stats.presented_tiles,
        dirty_stats.cached_tiles,
        metal.cached_tile_buffers(),
        metal.cached_tile_buffers()
    );

    Ok(())
}
