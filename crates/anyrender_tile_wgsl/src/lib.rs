//! 512x512 tiled WGSL compute backend for `anyrender`.
//!
//! Splits 2D scenes into 512x512 world-space tiles with per-tile primitive binning,
//! dirty-tile tracking, scroll-offset compositing, and off-screen tile eviction so
//! GPU memory stays bounded to visible tiles rather than full-viewport compute rings.

use anyrender::{Filter, Glyph, NormalizedCoord, Paint, PaintRef, PaintScene, RenderContext};
use kurbo::{Affine, Rect, Shape, Stroke, Vec2};
use peniko::{BlendMode, Color, Fill, FontData, StyleRef};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

pub mod cpu_ref;
pub mod glyph_raster;
#[cfg(feature = "wgpu")]
pub mod image_renderer;
#[cfg(feature = "wgpu")]
pub mod metal_shim;
#[cfg(feature = "wgpu")]
pub mod wgpu_executor;
#[cfg(feature = "wgpu")]
pub mod window_renderer;
#[cfg(feature = "wgpu")]
pub use image_renderer::TileImageRenderer;
#[cfg(feature = "wgpu")]
pub use window_renderer::{TileRendererOptions, TileWindowRenderer};

/// Tile edge length in physical pixels (512x512 = 1 MiB per BGRA8 tile).
pub const TILE_SIZE: u32 = 512;

/// WGSL compute shader source for rasterizing one 512x512 BGRA8 tile.
pub const TILE_RASTER_WGSL: &str = include_str!("../shaders/tile_raster.wgsl");

/// WGSL compute shader source for compositing 512x512 tiles into an output surface.
pub const TILE_PRESENT_WGSL: &str = include_str!("../shaders/tile_present.wgsl");

/// WGSL compute shader source for frosted-glass `backdrop-filter: blur(...)` inside a 512x512 tile.
pub const TILE_BACKDROP_BLUR_WGSL: &str = include_str!("../shaders/tile_backdrop_blur.wgsl");

/// Primitive kind tag shared with `shaders/tile_raster.wgsl`.
pub mod prim_kind {
    pub const FILL_ROUNDED_RECT: u32 = 0;
    pub const STROKE_ROUNDED_RECT: u32 = 1;
    pub const BOX_SHADOW: u32 = 2;
    pub const GLYPH_MASK: u32 = 3;
    pub const IMAGE_RGBA8: u32 = 4;
    pub const BACKDROP_BLUR: u32 = 5;
}

/// Uniform block matching `TileUniforms` in `shaders/tile_raster.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileUniforms {
    pub origin_x: f32,
    pub origin_y: f32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub prim_start: u32,
    pub prim_count: u32,
    pub clear_bgra: u32,
    pub preserve_dst: u32,
}

/// Uniform block matching `BlurUniforms` in `shaders/tile_backdrop_blur.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlurUniforms {
    pub origin_x: f32,
    pub origin_y: f32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub rect_x: f32,
    pub rect_y: f32,
    pub rect_w: f32,
    pub rect_h: f32,
    pub radius: f32,
    pub std_dev: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Uniform block matching `PresentUniforms` in `shaders/tile_present.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentUniforms {
    pub surface_width: u32,
    pub surface_height: u32,
    pub surface_stride_px: u32,
    pub tile_size: u32,
    pub scroll_x: i32,
    pub scroll_y: i32,
    pub tile_origin_x: i32,
    pub tile_origin_y: i32,
}

/// 48-byte GPU primitive record matching `TilePrimitive` in `shaders/tile_raster.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TilePrimitive {
    pub kind: u32,
    pub color_rgba: u32,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub radius: f32,
    pub extra0: f32,
    pub atlas_offset: u32,
    pub atlas_w: u32,
    pub atlas_h: u32,
    pub _pad: u32,
}

impl TilePrimitive {
    fn hash_into(&self, state: &mut u64) {
        let words = [
            self.kind,
            self.color_rgba,
            self.x.to_bits(),
            self.y.to_bits(),
            self.w.to_bits(),
            self.h.to_bits(),
            self.radius.to_bits(),
            self.extra0.to_bits(),
            self.atlas_offset,
            self.atlas_w,
            self.atlas_h,
        ];
        for word in words {
            *state ^= u64::from(word);
            *state = state.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            *state ^= *state >> 31;
        }
    }
}

/// Integer coordinate of a 512x512 tile in document/world space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileCoord {
    pub x: i32,
    pub y: i32,
}

impl TileCoord {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    pub const fn origin_px(self) -> (i32, i32) {
        (self.x * TILE_SIZE as i32, self.y * TILE_SIZE as i32)
    }
}

/// Cached per-tile primitive list and dirty state.
#[derive(Clone, Debug, Default)]
pub struct TileSlot {
    pub primitives: Vec<TilePrimitive>,
    pub content_hash: u64,
    pub dirty: bool,
}

/// Per-frame tile execution counters for side-by-side backend comparison.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameStats {
    pub rasterized_tiles: usize,
    pub presented_tiles: usize,
    pub evicted_tiles: usize,
    pub cached_tiles: usize,
}

/// Execution backend for 512x512 WGSL tiles, enabling side-by-side benchmarking and
/// pixel diffing between Apple Metal (`wgpu`/Metal) and direct Apple9 GPU (`ps-codegen` + `envyrs`).
pub trait TileExecutor {
    type Error;

    /// Rasterize one dirty 512x512 tile using `TILE_RASTER_WGSL`.
    fn raster_tile(
        &mut self,
        coord: TileCoord,
        uniforms: &TileUniforms,
        primitives: &[TilePrimitive],
        atlas_data: &[u32],
    ) -> Result<(), Self::Error>;

    /// Evict GPU backing storage for a tile removed from [`TileGrid`].
    fn evict_tile(&mut self, coord: TileCoord);

    /// Composite visible 512x512 tiles into the output surface using `TILE_PRESENT_WGSL`.
    fn present_tiles(&mut self, tiles: &[(TileCoord, PresentUniforms)]) -> Result<(), Self::Error>;
}

/// Manages a sparse grid of 512x512 tiles with dirty tracking, scroll compositing,
/// and off-screen eviction.
#[derive(Clone, Debug)]
pub struct TileGrid {
    viewport_width: u32,
    viewport_height: u32,
    scroll_x: i32,
    scroll_y: i32,
    tiles: FxHashMap<TileCoord, TileSlot>,
    atlas_data: Vec<u32>,
    atlas_hash: u64,
}

impl TileGrid {
    pub fn new(viewport_width: u32, viewport_height: u32) -> Self {
        Self {
            viewport_width,
            viewport_height,
            scroll_x: 0,
            scroll_y: 0,
            tiles: FxHashMap::default(),
            atlas_data: Vec::new(),
            atlas_hash: 0,
        }
    }

    pub fn set_viewport(&mut self, width: u32, height: u32) {
        self.viewport_width = width;
        self.viewport_height = height;
    }

    /// Update viewport scroll offset in physical pixels.
    /// Existing cached tiles remain clean; only newly exposed tiles will be rasterized.
    pub fn set_scroll(&mut self, scroll_x: i32, scroll_y: i32) {
        self.scroll_x = scroll_x;
        self.scroll_y = scroll_y;
    }

    pub fn scroll_offset(&self) -> (i32, i32) {
        (self.scroll_x, self.scroll_y)
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Return all tile coordinates intersecting the current scrolled viewport.
    pub fn visible_tiles(&self) -> Vec<TileCoord> {
        if self.viewport_width == 0 || self.viewport_height == 0 {
            return Vec::new();
        }
        let ts = TILE_SIZE as i32;
        let min_tx = self.scroll_x.div_euclid(ts);
        let min_ty = self.scroll_y.div_euclid(ts);
        let max_tx = (self.scroll_x + self.viewport_width as i32 - 1).div_euclid(ts);
        let max_ty = (self.scroll_y + self.viewport_height as i32 - 1).div_euclid(ts);
        let mut coords =
            Vec::with_capacity(((max_tx - min_tx + 1) * (max_ty - min_ty + 1)) as usize);
        for ty in min_ty..=max_ty {
            for tx in min_tx..=max_tx {
                coords.push(TileCoord::new(tx, ty));
            }
        }
        coords
    }

    /// Evict cached tiles outside the viewport plus `margin_tiles` on each side.
    pub fn evict_offscreen(&mut self, margin_tiles: i32) -> usize {
        self.evict_offscreen_with(margin_tiles, |_| {})
    }

    fn evict_offscreen_with(
        &mut self,
        margin_tiles: i32,
        mut on_evict: impl FnMut(TileCoord),
    ) -> usize {
        if self.viewport_width == 0 || self.viewport_height == 0 {
            let coords: Vec<TileCoord> = self.tiles.keys().copied().collect();
            self.tiles.clear();
            for coord in &coords {
                on_evict(*coord);
            }
            return coords.len();
        }
        let ts = TILE_SIZE as i32;
        let min_tx = self.scroll_x.div_euclid(ts) - margin_tiles;
        let min_ty = self.scroll_y.div_euclid(ts) - margin_tiles;
        let max_tx = (self.scroll_x + self.viewport_width as i32 - 1).div_euclid(ts) + margin_tiles;
        let max_ty = (self.scroll_y + self.viewport_height as i32 - 1).div_euclid(ts) + margin_tiles;
        let mut evicted = 0usize;
        self.tiles.retain(|&coord, _| {
            let keep = coord.x >= min_tx
                && coord.x <= max_tx
                && coord.y >= min_ty
                && coord.y <= max_ty;
            if !keep {
                on_evict(coord);
                evicted += 1;
            }
            keep
        });
        evicted
    }

    /// Bin a recorded [`TileScene`] into 512x512 tiles and mark only tiles whose
    /// primitive stream changed as dirty.
    pub fn sync_from_scene(&mut self, scene: &TileScene) {
        let ts = TILE_SIZE as f32;
        let mut next_bins: FxHashMap<TileCoord, Vec<TilePrimitive>> = FxHashMap::default();
        let visible: FxHashSet<TileCoord> = self.visible_tiles().into_iter().collect();

        for &coord in &visible {
            next_bins.entry(coord).or_default();
        }

        for prim in &scene.primitives {
            let expand = if prim.kind == prim_kind::BOX_SHADOW {
                prim.extra0 * 2.0
            } else if prim.kind == prim_kind::STROKE_ROUNDED_RECT {
                prim.extra0 * 0.5 + 1.0
            } else {
                1.0
            };
            let min_tx = ((prim.x - expand) / ts).floor() as i32;
            let min_ty = ((prim.y - expand) / ts).floor() as i32;
            let max_tx = ((prim.x + prim.w + expand) / ts).floor() as i32;
            let max_ty = ((prim.y + prim.h + expand) / ts).floor() as i32;

            for ty in min_ty..=max_ty {
                for tx in min_tx..=max_tx {
                    let coord = TileCoord::new(tx, ty);
                    if visible.is_empty() || visible.contains(&coord) {
                        next_bins.entry(coord).or_default().push(*prim);
                    }
                }
            }
        }

        let mut next_atlas_hash = 0xcbf2_9ce4_8422_2325u64;
        for &w in &scene.atlas_data {
            next_atlas_hash ^= u64::from(w);
            next_atlas_hash = next_atlas_hash.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        let atlas_changed = next_atlas_hash != self.atlas_hash
            || scene.atlas_data.len() != self.atlas_data.len();
        if atlas_changed {
            self.atlas_data = scene.atlas_data.clone();
            self.atlas_hash = next_atlas_hash;
        }

        for (coord, prims) in next_bins {
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let mut uses_atlas = false;
            for prim in &prims {
                prim.hash_into(&mut hash);
                if prim.atlas_w > 0 && prim.atlas_h > 0 {
                    uses_atlas = true;
                }
            }
            let slot = self.tiles.entry(coord).or_insert_with(|| TileSlot {
                primitives: Vec::new(),
                content_hash: 0,
                dirty: true,
            });
            if slot.content_hash != hash
                || slot.primitives.len() != prims.len()
                || (uses_atlas && atlas_changed)
            {
                slot.primitives = prims;
                slot.content_hash = hash;
                slot.dirty = true;
            }
        }
    }

    pub fn dirty_tiles(&self) -> Vec<TileCoord> {
        self.tiles
            .iter()
            .filter_map(|(&coord, slot)| slot.dirty.then_some(coord))
            .collect()
    }

    pub fn mark_clean(&mut self, coord: TileCoord) {
        if let Some(slot) = self.tiles.get_mut(&coord) {
            slot.dirty = false;
        }
    }

    /// Build the raster uniform block and primitive slice for one tile.
    pub fn pack_tile_dispatch(
        &self,
        coord: TileCoord,
        clear_bgra: u32,
    ) -> Option<(TileUniforms, &[TilePrimitive])> {
        let slot = self.tiles.get(&coord)?;
        let (ox, oy) = coord.origin_px();
        let uniforms = TileUniforms {
            origin_x: ox as f32,
            origin_y: oy as f32,
            tile_width: TILE_SIZE,
            tile_height: TILE_SIZE,
            prim_start: 0,
            prim_count: slot.primitives.len() as u32,
            clear_bgra,
            preserve_dst: 0,
        };
        Some((uniforms, &slot.primitives))
    }

    /// Build the present uniform block to composite one tile into an output surface.
    pub fn pack_present_uniforms(
        &self,
        coord: TileCoord,
        surface_width: u32,
        surface_height: u32,
        surface_stride_px: u32,
    ) -> PresentUniforms {
        let (ox, oy) = coord.origin_px();
        PresentUniforms {
            surface_width,
            surface_height,
            surface_stride_px,
            tile_size: TILE_SIZE,
            scroll_x: self.scroll_x,
            scroll_y: self.scroll_y,
            tile_origin_x: ox,
            tile_origin_y: oy,
        }
    }

    /// Execute one frame through any [`TileExecutor`] (Apple Metal or direct Apple9 GPU):
    /// evict off-screen tiles, rasterize only dirty tiles, and present all visible tiles.
    pub fn drive_frame<E: TileExecutor>(
        &mut self,
        exec: &mut E,
        clear_bgra: u32,
        surface_width: u32,
        surface_height: u32,
        surface_stride_px: u32,
        margin_tiles: i32,
    ) -> Result<FrameStats, E::Error> {
        let evicted = self.evict_offscreen_with(margin_tiles, |coord| exec.evict_tile(coord));
        let dirty = self.dirty_tiles();
        let mut rasterized = 0usize;
        for coord in dirty {
            if let Some((uniforms, prims)) = self.pack_tile_dispatch(coord, clear_bgra) {
                exec.raster_tile(coord, &uniforms, prims, &self.atlas_data)?;
                rasterized += 1;
            }
            self.mark_clean(coord);
        }
        let visible = self.visible_tiles();
        let present: Vec<(TileCoord, PresentUniforms)> = visible
            .into_iter()
            .map(|coord| {
                let u = self.pack_present_uniforms(
                    coord,
                    surface_width,
                    surface_height,
                    surface_stride_px,
                );
                (coord, u)
            })
            .collect();
        let presented = present.len();
        exec.present_tiles(&present)?;
        Ok(FrameStats {
            rasterized_tiles: rasterized,
            presented_tiles: presented,
            evicted_tiles: evicted,
            cached_tiles: self.tiles.len(),
        })
    }
}

/// Scene recorder implementing [`anyrender::PaintScene`] that lowers 2D commands
/// into compact GPU [`TilePrimitive`] records for 512x512 tiled rasterization.
#[derive(Clone, Debug, Default)]
pub struct TileScene {
    primitives: Vec<TilePrimitive>,
    atlas_data: Vec<u32>,
    glyph_cache: glyph_raster::GlyphRasterCache,
    clip_stack: Vec<Rect>,
    alpha_stack: Vec<f32>,
}

impl TileScene {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn primitives(&self) -> &[TilePrimitive] {
        &self.primitives
    }

    pub fn atlas_data(&self) -> &[u32] {
        &self.atlas_data
    }

    /// Push a raw R8 alpha mask (e.g. rasterized glyph) into the atlas and return its byte offset.
    pub fn push_glyph_mask(&mut self, alpha_bytes: &[u8]) -> u32 {
        let byte_offset = (self.atlas_data.len() * 4) as u32;
        for chunk in alpha_bytes.chunks(4) {
            let mut buf = [0u8; 4];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.atlas_data.push(u32::from_le_bytes(buf));
        }
        byte_offset
    }

    /// Push an RGBA8 image into the atlas and return its u32 word offset.
    pub fn push_image_rgba8(&mut self, rgba_bytes: &[u8]) -> u32 {
        let word_offset = self.atlas_data.len() as u32;
        for chunk in rgba_bytes.chunks_exact(4) {
            self.atlas_data
                .push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        word_offset
    }

    fn current_alpha(&self) -> f32 {
        self.alpha_stack.last().copied().unwrap_or(1.0)
    }

    fn clip_rect(&self, rect: Rect) -> Option<Rect> {
        let clipped = match self.clip_stack.last() {
            Some(clip) => rect.intersect(*clip),
            None => rect,
        };
        if clipped.width() > 0.0 && clipped.height() > 0.0 {
            Some(clipped)
        } else {
            None
        }
    }

    fn pack_paint_rgba(paint: PaintRef<'_>, alpha_mul: f32) -> u32 {
        let rgba = match paint {
            Paint::Solid(c) => {
                let srgba = c.to_rgba8();
                [srgba.r, srgba.g, srgba.b, srgba.a]
            }
            Paint::Gradient(g) => g
                .stops
                .first()
                .map(|stop| {
                    let srgba = stop.color.to_alpha_color::<color::Srgb>().to_rgba8();
                    [srgba.r, srgba.g, srgba.b, srgba.a]
                })
                .unwrap_or([0, 0, 0, 255]),
            Paint::Image(_) | Paint::Resource(_) | Paint::Custom(_) => [255, 255, 255, 255],
        };
        let a = ((f32::from(rgba[3]) * alpha_mul).clamp(0.0, 255.0) + 0.5) as u32;
        (u32::from(rgba[0]) << 24) | (u32::from(rgba[1]) << 16) | (u32::from(rgba[2]) << 8) | a
    }

    fn pack_color_rgba(c: Color, alpha_mul: f32) -> u32 {
        let srgba = c.to_rgba8();
        let a = ((f32::from(srgba.a) * alpha_mul).clamp(0.0, 255.0) + 0.5) as u32;
        (u32::from(srgba.r) << 24) | (u32::from(srgba.g) << 16) | (u32::from(srgba.b) << 8) | a
    }
}

impl RenderContext for TileScene {}

impl PaintScene for TileScene {
    fn reset(&mut self) {
        self.primitives.clear();
        self.atlas_data.clear();
        self.clip_stack.clear();
        self.alpha_stack.clear();
    }

    fn push_layer(
        &mut self,
        _blend: impl Into<BlendMode>,
        alpha: f32,
        transform: Affine,
        clip: &impl Shape,
        _filter: Option<Arc<Filter>>,
        backdrop_filter: Option<Arc<Filter>>,
    ) {
        let bounds = transform.transform_rect_bbox(clip.bounding_box());
        let next_clip = match self.clip_stack.last() {
            Some(prev) => prev.intersect(bounds),
            None => bounds,
        };
        if let Some(bf) = backdrop_filter {
            let mut max_sigma = 0.0f32;
            for node in bf.nodes() {
                if let anyrender::filters::FilterEffect::GaussianBlur(blur) = node.effect {
                    max_sigma = max_sigma.max(blur.std_deviation);
                }
            }
            if max_sigma > 0.0 && next_clip.width() > 0.0 && next_clip.height() > 0.0 {
                let [a, b, c, d, _, _] = transform.as_coeffs();
                let scale = ((a * a + b * b).sqrt() + (c * c + d * d).sqrt()) * 0.5;
                let sigma = max_sigma * (scale as f32).max(1.0);
                let radius = clip
                    .as_rounded_rect()
                    .map(|rr| (rr.radii().top_left * scale) as f32)
                    .unwrap_or(0.0);
                self.primitives.push(TilePrimitive {
                    kind: prim_kind::BACKDROP_BLUR,
                    color_rgba: 0,
                    x: next_clip.x0 as f32,
                    y: next_clip.y0 as f32,
                    w: next_clip.width() as f32,
                    h: next_clip.height() as f32,
                    radius,
                    extra0: sigma,
                    atlas_offset: 0,
                    atlas_w: 0,
                    atlas_h: 0,
                    _pad: 0,
                });
            }
        }
        self.clip_stack.push(next_clip);
        self.alpha_stack.push(self.current_alpha() * alpha);
    }

    fn push_clip_layer(&mut self, transform: Affine, clip: &impl Shape) {
        let bounds = transform.transform_rect_bbox(clip.bounding_box());
        let next_clip = match self.clip_stack.last() {
            Some(prev) => prev.intersect(bounds),
            None => bounds,
        };
        self.clip_stack.push(next_clip);
        self.alpha_stack.push(self.current_alpha());
    }

    fn pop_layer(&mut self) {
        self.clip_stack.pop();
        self.alpha_stack.pop();
    }

    fn stroke<'a>(
        &mut self,
        style: &Stroke,
        transform: Affine,
        brush: impl Into<PaintRef<'a>>,
        _brush_transform: Option<Affine>,
        shape: &impl Shape,
    ) {
        let bounds = transform.transform_rect_bbox(shape.bounding_box());
        let Some(rect) = self.clip_rect(bounds) else {
            return;
        };
        let paint = brush.into();
        let is_rect_like = shape.as_rect().is_some() || shape.as_rounded_rect().is_some();
        if !is_rect_like {
            if let Some(mask) = glyph_raster::rasterize_shape_stroke(shape, transform, style.width)
            {
                let mask_rect = Rect::new(
                    f64::from(mask.bearing_x),
                    f64::from(mask.bearing_y),
                    f64::from(mask.bearing_x + mask.width as f32),
                    f64::from(mask.bearing_y + mask.height as f32),
                );
                if let Some(clipped) = self.clip_rect(mask_rect) {
                    let offset = self.push_glyph_mask(&mask.alpha);
                    self.primitives.push(TilePrimitive {
                        kind: prim_kind::GLYPH_MASK,
                        color_rgba: Self::pack_paint_rgba(paint, self.current_alpha()),
                        x: clipped.x0 as f32,
                        y: clipped.y0 as f32,
                        w: clipped.width() as f32,
                        h: clipped.height() as f32,
                        radius: 0.0,
                        extra0: 0.0,
                        atlas_offset: offset,
                        atlas_w: mask.width,
                        atlas_h: mask.height,
                        _pad: 0,
                    });
                    return;
                }
            }
        }
        let radius = shape
            .as_rounded_rect()
            .map(|rr| rr.radii().top_left as f32)
            .unwrap_or(0.0);
        self.primitives.push(TilePrimitive {
            kind: prim_kind::STROKE_ROUNDED_RECT,
            color_rgba: Self::pack_paint_rgba(paint, self.current_alpha()),
            x: rect.x0 as f32,
            y: rect.y0 as f32,
            w: rect.width() as f32,
            h: rect.height() as f32,
            radius,
            extra0: style.width as f32,
            atlas_offset: 0,
            atlas_w: 0,
            atlas_h: 0,
            _pad: 0,
        });
    }

    fn fill<'a>(
        &mut self,
        style: Fill,
        transform: Affine,
        brush: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
    ) {
        let bounds = transform.transform_rect_bbox(shape.bounding_box());
        let Some(rect) = self.clip_rect(bounds) else {
            return;
        };
        let paint = brush.into();
        if let Paint::Image(img_brush) = paint {
            let img = img_brush.image;
            let raw = img.data.data();
            let iw = img.width as usize;
            let ih = img.height as usize;
            let expected = iw * ih * 4;
            if iw > 0 && ih > 0 && raw.len() >= expected {
                let img_xform = match brush_transform {
                    Some(bt) => transform * bt,
                    None => transform,
                };
                let img_world =
                    img_xform.transform_rect_bbox(Rect::new(0.0, 0.0, iw as f64, ih as f64));
                let draw_rect = rect.intersect(img_world);
                if draw_rect.width() <= 0.0 || draw_rect.height() <= 0.0 {
                    return;
                }
                let (sx0, sy0, sx1, sy1) = if img_world.width() > 0.0 && img_world.height() > 0.0 {
                    let u0 = ((draw_rect.x0 - img_world.x0) / img_world.width()).clamp(0.0, 1.0);
                    let v0 = ((draw_rect.y0 - img_world.y0) / img_world.height()).clamp(0.0, 1.0);
                    let u1 = ((draw_rect.x1 - img_world.x0) / img_world.width()).clamp(0.0, 1.0);
                    let v1 = ((draw_rect.y1 - img_world.y0) / img_world.height()).clamp(0.0, 1.0);
                    let x0 = ((u0 * iw as f64).floor() as usize).min(iw);
                    let y0 = ((v0 * ih as f64).floor() as usize).min(ih);
                    let x1 = ((u1 * iw as f64).ceil() as usize).clamp(x0, iw);
                    let y1 = ((v1 * ih as f64).ceil() as usize).clamp(y0, ih);
                    (x0, y0, x1, y1)
                } else {
                    (0, 0, iw, ih)
                };
                let cw = sx1.saturating_sub(sx0);
                let ch = sy1.saturating_sub(sy0);
                if cw == 0 || ch == 0 {
                    return;
                }
                let offset = if sx0 == 0 && sy0 == 0 && cw == iw && ch == ih {
                    self.push_image_rgba8(&raw[..expected])
                } else {
                    let word_offset = self.atlas_data.len() as u32;
                    for y in sy0..sy1 {
                        let row_start = (y * iw + sx0) * 4;
                        let row_end = row_start + cw * 4;
                        for chunk in raw[row_start..row_end].chunks_exact(4) {
                            self.atlas_data.push(u32::from_le_bytes([
                                chunk[0], chunk[1], chunk[2], chunk[3],
                            ]));
                        }
                    }
                    word_offset
                };
                let alpha = (self.current_alpha() * img_brush.sampler.alpha).clamp(0.0, 1.0);
                let a = ((alpha * 255.0) + 0.5) as u32;
                self.primitives.push(TilePrimitive {
                    kind: prim_kind::IMAGE_RGBA8,
                    color_rgba: 0xFFFF_FF00 | (a & 255),
                    x: draw_rect.x0 as f32,
                    y: draw_rect.y0 as f32,
                    w: draw_rect.width() as f32,
                    h: draw_rect.height() as f32,
                    radius: 0.0,
                    extra0: 0.0,
                    atlas_offset: offset,
                    atlas_w: cw as u32,
                    atlas_h: ch as u32,
                    _pad: 0,
                });
                return;
            }
        }
        let is_rect_like = shape.as_rect().is_some() || shape.as_rounded_rect().is_some();
        if !is_rect_like {
            if let Some(mask) = glyph_raster::rasterize_shape_fill(shape, transform, style) {
                let mask_rect = Rect::new(
                    f64::from(mask.bearing_x),
                    f64::from(mask.bearing_y),
                    f64::from(mask.bearing_x + mask.width as f32),
                    f64::from(mask.bearing_y + mask.height as f32),
                );
                if let Some(clipped) = self.clip_rect(mask_rect) {
                    let offset = self.push_glyph_mask(&mask.alpha);
                    self.primitives.push(TilePrimitive {
                        kind: prim_kind::GLYPH_MASK,
                        color_rgba: Self::pack_paint_rgba(paint, self.current_alpha()),
                        x: clipped.x0 as f32,
                        y: clipped.y0 as f32,
                        w: clipped.width() as f32,
                        h: clipped.height() as f32,
                        radius: 0.0,
                        extra0: 0.0,
                        atlas_offset: offset,
                        atlas_w: mask.width,
                        atlas_h: mask.height,
                        _pad: 0,
                    });
                    return;
                }
            }
        }
        let radius = shape
            .as_rounded_rect()
            .map(|rr| rr.radii().top_left as f32)
            .unwrap_or(0.0);
        self.primitives.push(TilePrimitive {
            kind: prim_kind::FILL_ROUNDED_RECT,
            color_rgba: Self::pack_paint_rgba(paint, self.current_alpha()),
            x: rect.x0 as f32,
            y: rect.y0 as f32,
            w: rect.width() as f32,
            h: rect.height() as f32,
            radius,
            extra0: 0.0,
            atlas_offset: 0,
            atlas_w: 0,
            atlas_h: 0,
            _pad: 0,
        });
    }

    fn draw_glyphs<'a, 's: 'a>(
        &'s mut self,
        font: &'a FontData,
        font_size: f32,
        _hint: bool,
        _normalized_coords: &'a [NormalizedCoord],
        _embolden: Vec2,
        _style: impl Into<StyleRef<'a>>,
        brush: impl Into<PaintRef<'a>>,
        brush_alpha: f32,
        transform: Affine,
        glyph_transform: Option<Affine>,
        glyphs: impl Iterator<Item = Glyph> + Clone,
    ) {
        let xform = match glyph_transform {
            Some(gt) => transform * gt,
            None => transform,
        };
        let color_rgba = Self::pack_paint_rgba(brush.into(), self.current_alpha() * brush_alpha);
        let blob_id = font.data.id();
        let font_bytes = font.data.data();
        let font_index = font.index;

        for glyph in glyphs {
            let Some(raster) = self
                .glyph_cache
                .rasterize(blob_id, font_bytes, font_index, glyph.id, font_size)
                .cloned()
            else {
                continue;
            };
            let local = Rect::new(
                f64::from(glyph.x + raster.bearing_x),
                f64::from(glyph.y + raster.bearing_y),
                f64::from(glyph.x + raster.bearing_x + raster.width as f32),
                f64::from(glyph.y + raster.bearing_y + raster.height as f32),
            );
            let bounds = xform.transform_rect_bbox(local);
            if let Some(rect) = self.clip_rect(bounds) {
                let offset = self.push_glyph_mask(&raster.alpha);
                self.primitives.push(TilePrimitive {
                    kind: prim_kind::GLYPH_MASK,
                    color_rgba,
                    x: rect.x0 as f32,
                    y: rect.y0 as f32,
                    w: rect.width() as f32,
                    h: rect.height() as f32,
                    radius: 0.0,
                    extra0: 0.0,
                    atlas_offset: offset,
                    atlas_w: raster.width,
                    atlas_h: raster.height,
                    _pad: 0,
                });
            }
        }
    }

    fn draw_box_shadow(
        &mut self,
        transform: Affine,
        rect: Rect,
        brush: Color,
        radius: f64,
        std_dev: f64,
    ) {
        let bounds = transform.transform_rect_bbox(rect);
        let Some(clipped) = self.clip_rect(bounds) else {
            return;
        };
        self.primitives.push(TilePrimitive {
            kind: prim_kind::BOX_SHADOW,
            color_rgba: Self::pack_color_rgba(brush, self.current_alpha()),
            x: clipped.x0 as f32,
            y: clipped.y0 as f32,
            w: clipped.width() as f32,
            h: clipped.height() as f32,
            radius: radius as f32,
            extra0: std_dev as f32,
            atlas_offset: 0,
            atlas_w: 0,
            atlas_h: 0,
            _pad: 0,
        });
    }
}
