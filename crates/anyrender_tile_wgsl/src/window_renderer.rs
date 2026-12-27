//! [`anyrender::WindowRenderer`] implementation backed by the 512x512 tiled WGSL pipeline.
//!
//! Drops Vello's 25-shader full-screen compute pipeline in favor of `TILE_RASTER_WGSL`
//! and `TILE_PRESENT_WGSL`, keeping GPU memory bounded to visible 512x512 tiles.

use crate::wgpu_executor::WgpuTileExecutor;
use crate::{TileGrid, TileScene};
use anyrender::{
    CompositeAlphaMode, PaintScene, RenderContext, RendererConfig, WindowHandle, WindowRenderer,
};
use peniko::Color;
use std::sync::Arc;

/// Configuration options for [`TileWindowRenderer`].
#[derive(Clone, Debug)]
pub struct TileRendererOptions {
    pub base_color: Color,
    pub composite_alpha_mode: CompositeAlphaMode,
}

impl Default for TileRendererOptions {
    fn default() -> Self {
        Self {
            base_color: Color::WHITE,
            composite_alpha_mode: CompositeAlphaMode::Opaque,
        }
    }
}

impl TileRendererOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn base_color(mut self, color: Color) -> Self {
        self.base_color = color;
        self
    }

    pub fn composite_alpha_mode(mut self, mode: CompositeAlphaMode) -> Self {
        self.composite_alpha_mode = mode;
        self
    }
}

impl From<RendererConfig> for TileRendererOptions {
    fn from(config: RendererConfig) -> Self {
        Self {
            base_color: config.base_color.unwrap_or(Color::WHITE),
            composite_alpha_mode: config
                .composite_alpha_mode
                .unwrap_or(CompositeAlphaMode::Opaque),
        }
    }
}

fn color_to_bgra8(c: Color) -> u32 {
    let s = c.to_rgba8();
    u32::from(s.b) | (u32::from(s.g) << 8) | (u32::from(s.r) << 16) | (u32::from(s.a) << 24)
}

struct ActiveTileSurface {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    executor: WgpuTileExecutor,
    grid: TileGrid,
    scene: TileScene,
}

/// Drop-in [`anyrender::WindowRenderer`] running the 512x512 tiled WGSL pipeline.
pub struct TileWindowRenderer {
    options: TileRendererOptions,
    active: Option<ActiveTileSurface>,
}

impl Default for TileWindowRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl TileWindowRenderer {
    pub fn new() -> Self {
        Self::with_options(TileRendererOptions::default())
    }

    pub fn with_options(options: impl Into<TileRendererOptions>) -> Self {
        Self {
            options: options.into(),
            active: None,
        }
    }
}

impl RenderContext for TileWindowRenderer {}

impl WindowRenderer for TileWindowRenderer {
    type ScenePainter<'a>
        = TileScene
    where
        Self: 'a;

    fn resume<F: FnOnce() + 'static>(
        &mut self,
        window: Arc<dyn WindowHandle>,
        width: u32,
        height: u32,
        on_ready: F,
    ) {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL | wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(desc);

        let Ok(surface) = instance.create_surface(window) else {
            return;
        };
        let Ok(adapter) = pollster::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            },
        )) else {
            return;
        };
        let adapter_name = format!(
            "{} ({:?})",
            adapter.get_info().name,
            adapter.get_info().backend
        );
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| *f == wgpu::TextureFormat::Bgra8Unorm)
            .unwrap_or(caps.formats[0]);
        let alpha_mode = match self.options.composite_alpha_mode {
            CompositeAlphaMode::Transparent => caps
                .alpha_modes
                .iter()
                .copied()
                .find(|m| *m == wgpu::CompositeAlphaMode::PostMultiplied)
                .unwrap_or(caps.alpha_modes[0]),
            _ => caps
                .alpha_modes
                .iter()
                .copied()
                .find(|m| *m == wgpu::CompositeAlphaMode::Opaque)
                .unwrap_or(caps.alpha_modes[0]),
        };

        let w = width.max(1);
        let h = height.max(1);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
            format,
            width: w,
            height: h,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let executor = WgpuTileExecutor::from_device(device, queue, adapter_name, w, h);
        self.active = Some(ActiveTileSurface {
            surface,
            config,
            executor,
            grid: TileGrid::new(w, h),
            scene: TileScene::new(),
        });
        on_ready();
    }

    fn complete_resume(&mut self) -> bool {
        self.active.is_some()
    }

    fn suspend(&mut self) {
        self.active = None;
    }

    fn is_active(&self) -> bool {
        self.active.is_some()
    }

    fn set_size(&mut self, width: u32, height: u32) {
        let Some(active) = self.active.as_mut() else {
            return;
        };
        let w = width.max(1);
        let h = height.max(1);
        if active.config.width == w && active.config.height == h {
            return;
        }
        active.config.width = w;
        active.config.height = h;
        active
            .surface
            .configure(active.executor.device(), &active.config);
        active.executor.resize_surface(w, h);
        active.grid.set_viewport(w, h);
    }

    fn render<F: FnOnce(&mut Self::ScenePainter<'_>)>(&mut self, draw_fn: F) {
        let Some(active) = self.active.as_mut() else {
            return;
        };
        let w = active.config.width;
        let h = active.config.height;
        if w == 0 || h == 0 {
            return;
        }

        active.scene.reset();
        draw_fn(&mut active.scene);
        active.grid.sync_from_scene(&active.scene);

        let clear_bgra = color_to_bgra8(self.options.base_color);
        let stride_px = active.executor.surface_stride_px();
        if active
            .grid
            .drive_frame(&mut active.executor, clear_bgra, w, h, stride_px, 1)
            .is_err()
        {
            return;
        }

        let frame = match active.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            _ => {
                active
                    .surface
                    .configure(active.executor.device(), &active.config);
                return;
            }
        };

        let mut encoder = active
            .executor
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tile_window_present"),
            });
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: active.executor.surface_buffer(),
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride_px * 4),
                    rows_per_image: Some(h),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: &frame.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        active.executor.queue().submit(Some(encoder.finish()));
        frame.present();

        if let Ok(dump_path) = std::env::var("CHUZZ_TILE_DUMP") {
            if !dump_path.is_empty() && !active.scene.primitives().is_empty() {
                if let Ok(bgra) = active.executor.readback_surface() {
                    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
                    ppm.reserve((w as usize) * (h as usize) * 3);
                    for px in bgra.chunks_exact(4) {
                        ppm.push(px[2]);
                        ppm.push(px[1]);
                        ppm.push(px[0]);
                    }
                    let _ = std::fs::write(&dump_path, &ppm);
                }
            }
        }
    }
}
