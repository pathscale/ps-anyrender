//! [`anyrender::ImageRenderer`] implementation backed by the 512x512 tiled WGSL pipeline,
//! enabling headless WPT CSS reftests (`ps-blitz/wpt/runner`) and offline visual parity tests.

use crate::wgpu_executor::WgpuTileExecutor;
use crate::{TileGrid, TileScene};
use anyrender::{ImageRenderer, PaintScene, RenderContext};

/// Offscreen image renderer executing `TILE_RASTER_WGSL`, `TILE_BACKDROP_BLUR_WGSL`,
/// and `TILE_PRESENT_WGSL` on the GPU and returning RGBA8 pixels.
pub struct TileImageRenderer {
    width: u32,
    height: u32,
    executor: WgpuTileExecutor,
    grid: TileGrid,
    scene: TileScene,
}

impl RenderContext for TileImageRenderer {}

impl ImageRenderer for TileImageRenderer {
    type ScenePainter<'a>
        = TileScene
    where
        Self: 'a;

    fn new(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let executor = WgpuTileExecutor::new(w, h)
            .expect("TileImageRenderer: failed to initialize wgpu Metal/Vulkan executor");
        Self {
            width: w,
            height: h,
            executor,
            grid: TileGrid::new(w, h),
            scene: TileScene::new(),
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.width == w && self.height == h {
            return;
        }
        self.width = w;
        self.height = h;
        self.executor.resize_surface(w, h);
        self.grid.set_viewport(w, h);
    }

    fn reset(&mut self) {
        self.scene.reset();
    }

    fn render_to_vec<F: FnOnce(&mut Self::ScenePainter<'_>)>(
        &mut self,
        draw_fn: F,
        vec: &mut Vec<u8>,
    ) {
        let byte_len = (self.width as usize) * (self.height as usize) * 4;
        vec.resize(byte_len, 0);
        self.render(draw_fn, vec);
    }

    fn render<F: FnOnce(&mut Self::ScenePainter<'_>)>(&mut self, draw_fn: F, buffer: &mut [u8]) {
        self.scene.reset();
        draw_fn(&mut self.scene);
        self.grid.sync_from_scene(&self.scene);
        let stride_px = self.executor.surface_stride_px();
        if self
            .grid
            .drive_frame(&mut self.executor, 0xFFFF_FFFF, self.width, self.height, stride_px, 1)
            .is_err()
        {
            return;
        }
        self.executor.wait_idle();
        if let Ok(bgra) = self.executor.readback_surface() {
            // Convert BGRA8 -> RGBA8 expected by `anyrender::ImageRenderer`.
            let n = bgra.len().min(buffer.len()) / 4;
            for i in 0..n {
                let b = i * 4;
                buffer[b] = bgra[b + 2];
                buffer[b + 1] = bgra[b + 1];
                buffer[b + 2] = bgra[b];
                buffer[b + 3] = bgra[b + 3];
            }
        }
    }
}
