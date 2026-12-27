use std::sync::{Arc, Mutex};

use anyrender::{Filter, NormalizedCoord, Paint, PaintRef, PaintScene, RenderContext};
use glifo::FontEmbolden;
use kurbo::{Affine, BezPath, Diagonal2, Rect, Shape, Stroke};
#[cfg(feature = "filters")]
use peniko::color::PremulRgba8;
use peniko::{BlendMode, Color, Fill, FontData, ImageBrush, StyleRef};
#[cfg(feature = "filters")]
use vello_common::{
    filter::{gaussian_blur::plan_decimated_blur, FilterData},
    filter_effects::{EdgeMode, FilterPrimitive},
    geometry::RectU16,
    strip_generator::{StripGenerator, StripStorage},
    tile::Tile,
    util::{extract_scales, strip_bbox},
};
use vello_cpu::{ImageSource, PaintType, Pixmap};

use crate::ImageCache;

const DEFAULT_TOLERANCE: f64 = 0.1;
#[cfg(feature = "filters")]
const MAX_BACKDROP_RENDERS: usize = 8;
/// Combined pixel storage for backdrop captures and Vello's filter surfaces.
#[cfg(feature = "filters")]
const MAX_EFFECT_PIXELS: usize = 128 * 1024 * 1024 / size_of::<PremulRgba8>();

#[cfg(feature = "filters")]
#[derive(Clone, Copy, Default)]
struct FilterSurfaces {
    layers: usize,
    scratch_users: usize,
    shadow: bool,
    max_width: usize,
    max_height: usize,
}

#[cfg(feature = "filters")]
impl FilterSurfaces {
    fn record(&mut self, data: &FilterData) -> Option<()> {
        self.layers = self.layers.checked_add(1)?;
        match data.filter.graph.primitives[0] {
            FilterPrimitive::GaussianBlur { .. } => {
                self.scratch_users = self.scratch_users.checked_add(1)?;
            }
            FilterPrimitive::DropShadow { .. } => {
                self.scratch_users = self.scratch_users.checked_add(1)?;
                self.shadow = true;
            }
            _ => {}
        }
        Some(())
    }

    fn backdrop_limit(self) -> Option<usize> {
        // Vello holds one pixmap per recorded filter, plus a reusable blur
        // scratch pixmap and at most one shadow clone. With multiple users,
        // scratch Vec growth can transiently hold the old allocation (smaller
        // than the new request) and up to twice the largest requested size.
        let scratch = match self.scratch_users {
            0 => 0,
            1 => 1,
            _ => 3,
        };
        let surfaces = self
            .layers
            .checked_add(scratch)?
            .checked_add(usize::from(self.shadow))?;
        let pixels = self
            .max_width
            .checked_mul(self.max_height)?
            .checked_mul(surfaces)?;
        MAX_EFFECT_PIXELS.checked_sub(pixels)
    }
}

#[cfg(feature = "filters")]
#[derive(Default)]
struct BackdropSnapshots {
    renders: usize,
    retained_pixels: usize,
    scratch: Option<Pixmap>,
}

#[cfg(feature = "filters")]
impl BackdropSnapshots {
    fn reset(&mut self) {
        self.renders = 0;
        self.retained_pixels = 0;
    }

    fn keep_scratch_for(&mut self, width: u16, height: u16) {
        if self
            .scratch
            .as_ref()
            .is_some_and(|scratch| (scratch.width(), scratch.height()) != (width, height))
        {
            self.scratch = None;
        }
    }

    fn fit(&mut self, limit: usize) -> Option<()> {
        let remaining = limit.checked_sub(self.retained_pixels)?;
        if self
            .scratch
            .as_ref()
            .is_some_and(|scratch| scratch.capacity() > remaining)
        {
            self.scratch = None;
        }
        Some(())
    }

    fn allocate(&mut self, region: RectU16, frame: RectU16, limit: usize) -> Option<Pixmap> {
        let crop = region != frame;
        let pixels = pixel_count(region.width(), region.height())?;
        let scratch_pixels = match &self.scratch {
            Some(scratch) => scratch.capacity(),
            None if crop => pixel_count(frame.width(), frame.height())?,
            None => 0,
        };
        let remaining = limit.checked_sub(self.retained_pixels)?;
        let renders = self.renders.checked_add(1)?;
        if pixels > remaining {
            return None;
        }

        let snapshot = if pixels.checked_add(scratch_pixels)? > remaining {
            // A full capture can take ownership of the frame-sized scratch.
            if crop || scratch_pixels > remaining {
                return None;
            }
            self.scratch.take()?
        } else {
            let snapshot = try_backdrop_pixmap(region.width(), region.height())?;
            let remaining = remaining.checked_sub(snapshot.capacity())?;
            if scratch_pixels > remaining {
                return None;
            }
            if crop && self.scratch.is_none() {
                let scratch = try_backdrop_pixmap(frame.width(), frame.height())?;
                if scratch.capacity() > remaining {
                    return None;
                }
                self.scratch = Some(scratch);
            }
            snapshot
        };
        self.retained_pixels = self.retained_pixels.checked_add(snapshot.capacity())?;
        self.renders = renders;
        Some(snapshot)
    }
}

#[cfg(feature = "filters")]
fn pixel_count(width: u16, height: u16) -> Option<usize> {
    usize::from(width).checked_mul(usize::from(height))
}

#[cfg(feature = "filters")]
fn try_backdrop_pixmap(width: u16, height: u16) -> Option<Pixmap> {
    let len = pixel_count(width, height)?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(len).ok()?;
    pixels.resize(len, PremulRgba8::from_u32(0));
    Some(Pixmap::from_parts(pixels, width, height))
}

fn anyrender_paint_to_vello_cpu_paint<'a>(
    paint: PaintRef<'a>,
    cache: Option<&Arc<Mutex<ImageCache>>>,
) -> PaintType {
    match paint {
        Paint::Solid(alpha_color) => PaintType::Solid(alpha_color),
        Paint::Gradient(gradient) => PaintType::Gradient(gradient.clone()),
        Paint::Image(image) => {
            let converted = if let Some(cache) = cache {
                cache
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .convert(image.image)
            } else {
                #[cfg(not(feature = "experimental_image_cache"))]
                let converted = ImageSource::from_peniko_image_data(image.image);
                #[cfg(feature = "experimental_image_cache")]
                let converted = convert_image_cached(image.image);
                converted
            };
            PaintType::Image(ImageBrush {
                image: converted,
                sampler: image.sampler,
            })
        }
        // TODO: custom paint
        Paint::Resource(_) => PaintType::Solid(peniko::color::palette::css::TRANSPARENT),
        Paint::Custom(_) => PaintType::Solid(peniko::color::palette::css::TRANSPARENT),
    }
}

#[cfg(feature = "experimental_image_cache")]
fn convert_image_cached(image: &peniko::ImageData) -> ImageSource {
    use std::collections::HashMap;
    use std::sync::{LazyLock, Mutex};
    static CACHE: LazyLock<Mutex<HashMap<u64, ImageSource>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));

    let mut map = CACHE.lock().unwrap();
    let id = image.data.id();
    map.entry(id)
        .or_insert_with(|| ImageSource::from_peniko_image_data(image))
        .clone()
}

/// One layer open on `render_ctx`, kept so it can be closed and reopened.
///
/// Everything `push_layer` was given, because reopening has to reproduce it
/// exactly: a clip that came back a fraction different would move the seam
/// between the two halves of the layer's content.
#[derive(Clone)]
struct OpenLayer {
    transform: Affine,
    clip: Option<BezPath>,
    blend: Option<BlendMode>,
    alpha: Option<f32>,
    #[cfg(feature = "filters")]
    filter: Option<FilterData>,
}

pub struct VelloCpuScenePainter {
    // Raw Vello filter calls would bypass surface admission and layer tracking.
    pub(crate) render_ctx: vello_cpu::RenderContext,
    pub resources: vello_cpu::Resources,
    image_cache: Option<Arc<Mutex<ImageCache>>>,
    /// The layers open on `render_ctx` right now, outermost first.
    ///
    /// A backdrop snapshot is only legal at depth zero: `render_to_pixmap`
    /// asserts `!wide.has_layers()`, and asking for one while a layer is open
    /// aborts the process rather than dropping an effect. Blitz-style painters
    /// reach `push_layer` several frames deep, so on a real page that depth is
    /// never zero and this backend used to decline every backdrop it was asked
    /// for. Recording the stack is what lets it unwind to zero, take the
    /// snapshot, and put the stack back. See `paint_filtered_backdrop`.
    layers: Vec<OpenLayer>,
    #[cfg(feature = "filters")]
    backdrops: BackdropSnapshots,
    #[cfg(feature = "filters")]
    filter_surfaces: FilterSurfaces,
}

impl VelloCpuScenePainter {
    /// A painter over a fresh `width` by `height` context.
    ///
    /// A constructor rather than a struct literal because the layer stack is
    /// private: it is an invariant of this type that it mirrors what is open on
    /// `render_ctx`, and a caller that could set it could break the snapshot.
    pub fn new(width: u16, height: u16) -> Self {
        Self {
            render_ctx: vello_cpu::RenderContext::new(width, height),
            resources: vello_cpu::Resources::new(),
            image_cache: None,
            layers: Vec::new(),
            #[cfg(feature = "filters")]
            backdrops: BackdropSnapshots::default(),
            #[cfg(feature = "filters")]
            filter_surfaces: FilterSurfaces::default(),
        }
    }

    /// Share a bounded image conversion cache across painters and frames.
    ///
    /// Without this opt-in, the existing experimental feature retains its
    /// original behavior.
    pub fn with_image_cache(mut self, cache: Arc<Mutex<ImageCache>>) -> Self {
        self.image_cache = Some(cache);
        self
    }

    /// How many layers are open. Was a public field; kept as a reader because
    /// it is genuinely useful to a caller and costs nothing.
    pub fn open_layers(&self) -> usize {
        self.layers.len()
    }

    /// Use anti-aliasing with `None`, or set a coverage threshold.
    ///
    /// With a threshold, pixels are fully painted only when their coverage
    /// exceeds it.
    pub fn set_aliasing_threshold(&mut self, threshold: Option<u8>) {
        self.render_ctx.set_aliasing_threshold(threshold);
    }

    pub fn set_fill_rule(&mut self, fill_rule: Fill) {
        self.render_ctx.set_fill_rule(fill_rule);
    }

    /// Reset the recorded scene and all per-frame backdrop bookkeeping.
    pub fn reset(&mut self) {
        self.render_ctx.reset();
        self.layers.clear();
        #[cfg(feature = "filters")]
        {
            self.backdrops.reset();
            self.filter_surfaces = FilterSurfaces::default();
        }
    }

    /// Start a fresh scene at the requested dimensions.
    pub fn resize(&mut self, width: u16, height: u16) {
        self.render_ctx = vello_cpu::RenderContext::new(width, height);
        self.layers.clear();
        #[cfg(feature = "filters")]
        {
            self.backdrops.reset();
            self.backdrops.keep_scratch_for(width, height);
            self.filter_surfaces = FilterSurfaces::default();
        }
    }

    /// Push a layer onto the context and remember it.
    fn open(&mut self, layer: OpenLayer) {
        self.render_ctx.set_transform(layer.transform);
        #[cfg(feature = "filters")]
        let filter = layer.filter.as_ref().map(|data| data.filter.clone());
        #[cfg(not(feature = "filters"))]
        let filter = None;
        self.render_ctx
            .push_layer(layer.clip.as_ref(), layer.blend, layer.alpha, None, filter);
        self.layers.push(layer);
    }

    /// Close every open layer, leaving the context at depth zero.
    ///
    /// The stack itself is kept: this is half of a round trip, and the caller
    /// puts it back with [`Self::rewind`].
    #[cfg(feature = "filters")]
    fn unwind(&mut self) {
        for _ in 0..self.layers.len() {
            self.render_ctx.pop_layer();
        }
    }

    /// Reopen everything [`Self::unwind`] closed, in the order it was pushed.
    #[cfg(feature = "filters")]
    fn rewind(&mut self) {
        for layer in std::mem::take(&mut self.layers) {
            self.open(layer);
        }
    }
    pub fn finish(mut self) -> Pixmap {
        let mut pixmap = Pixmap::new(self.render_ctx.width(), self.render_ctx.height());
        // `render_to_pixmap(resources, target)` became `render(target, resources)`
        // in vello_cpu 0.2: the same two operands, in the opposite order.
        self.render_ctx.render(&mut pixmap, &mut self.resources);
        pixmap
    }

    /// Find the part of the backdrop sampled by the filter under the clip.
    /// Keep the full source when the filter can sample across the frame or
    /// when the enclosing filter changes the coordinate space of the clip.
    #[cfg(feature = "filters")]
    fn backdrop_region(
        &self,
        filter: &vello_common::filter_effects::Filter,
        transform: Affine,
        clip: &BezPath,
        frame: RectU16,
    ) -> Option<RectU16> {
        let [a, b, c, d, e, f] = transform.as_coeffs();
        if ![a, b, c, d, e, f].into_iter().all(f64::is_finite) {
            return None;
        }
        let blur_scale = || {
            let (sx, sy) = extract_scales(&transform);
            (sx + sy) / 2.0
        };
        let device_offset = |dx: f32, dy: f32| {
            let (dx, dy) = (f64::from(dx), f64::from(dy));
            ((a * dx + c * dy) as f32, (b * dx + d * dy) as f32)
        };
        let (radius, dx, dy) = match filter.graph.primitives[0] {
            FilterPrimitive::GaussianBlur {
                std_deviation,
                edge_mode,
            } => {
                let sigma = std_deviation * blur_scale();
                if !(sigma * sigma).is_finite() {
                    return None;
                }
                if edge_mode == EdgeMode::Wrap {
                    return Some(frame);
                }
                let (levels, _, kernel_size) = plan_decimated_blur(sigma);
                let Some(scale) = 1_u32.checked_shl(levels as u32) else {
                    return Some(frame);
                };
                // The final convolution uses the reduced grid. Each reduction
                // and reconstruction also samples neighbors at its own scale.
                let radius = (f64::from(kernel_size / 2) + 4.0) * f64::from(scale);
                (radius, 0.0, 0.0)
            }
            FilterPrimitive::Offset { dx, dy } => {
                let (dx, dy) = device_offset(dx, dy);
                if !dx.is_finite() || !dy.is_finite() {
                    return None;
                }
                (0.0, f64::from(dx.round()), f64::from(dy.round()))
            }
            FilterPrimitive::DropShadow {
                dx,
                dy,
                std_deviation,
                ..
            } => {
                let sigma = std_deviation * blur_scale();
                let (dx, dy) = device_offset(dx, dy);
                return ((sigma * sigma).is_finite() && dx.is_finite() && dy.is_finite())
                    .then_some(frame);
            }
            FilterPrimitive::Flood { .. } => return Some(frame),
            // The pinned CPU backend cannot prepare the other primitives.
            _ => return None,
        };
        if self.layers.iter().any(|layer| layer.filter.is_some()) {
            return Some(frame);
        }

        // Use the same pre-shift transform and padded viewport as push_layer.
        // Existing clip paths can only narrow the coverage.
        let padding = FilterData::new(filter.clone(), transform).source_padding;
        let width = frame
            .width()
            .saturating_add(padding.left)
            .saturating_add(padding.right);
        let height = frame
            .height()
            .saturating_add(padding.top)
            .saturating_add(padding.bottom);
        if width > u16::MAX - Tile::WIDTH || height > u16::MAX - Tile::HEIGHT {
            return Some(frame);
        }
        let mut generator =
            StripGenerator::new(width, height, self.render_ctx.render_settings().level);
        let mut storage = StripStorage::default();
        generator.generate_filled_path(
            clip,
            *self.render_ctx.fill_rule(),
            transform,
            None,
            &mut storage,
            None,
        );
        let bounds = strip_bbox(&storage.strips)?.intersect(frame);
        if bounds.is_empty() {
            return None;
        }
        let output = Rect::new(
            f64::from(bounds.x0),
            f64::from(bounds.y0),
            f64::from(bounds.x1),
            f64::from(bounds.y1),
        );
        let needed = output
            .union(output - kurbo::Vec2::new(dx, dy))
            .inflate(radius, radius);
        if needed.x0 <= 0.0
            || needed.y0 <= 0.0
            || needed.x1 >= f64::from(frame.x1)
            || needed.y1 >= f64::from(frame.y1)
        {
            return Some(frame);
        }
        Some(RectU16::new(
            needed.x0 as u16,
            needed.y0 as u16,
            needed.x1 as u16,
            needed.y1 as u16,
        ))
    }

    /// Include the new layer and its potential contribution to every ancestor.
    #[cfg(feature = "filters")]
    fn plan_filter(&self, filter: &FilterData, reopening: bool) -> Option<FilterSurfaces> {
        let mut surfaces = self.filter_surfaces;
        let mut width = usize::from(self.render_ctx.width());
        let mut height = usize::from(self.render_ctx.height());
        let ancestors = self.layers.iter().filter_map(|layer| layer.filter.as_ref());
        for data in ancestors.clone().chain(std::iter::once(filter)) {
            // Each filter's source viewport includes the padding of every
            // ancestor. When a child is popped, its output bbox can extend
            // the ancestor's input bbox before the ancestor's own padding.
            // Bound both by ignoring the left/top shifts when compositing.
            let source = data.source_padding;
            width = width.checked_add(
                usize::from(source.left)
                    + usize::from(source.right)
                    + usize::from(data.filter_padding.right),
            )?;
            height = height.checked_add(
                usize::from(source.top)
                    + usize::from(source.bottom)
                    + usize::from(data.filter_padding.bottom),
            )?;
        }
        let width = width.checked_next_multiple_of(usize::from(Tile::WIDTH))?;
        let height = height.checked_next_multiple_of(usize::from(Tile::HEIGHT))?;
        if width > usize::from(u16::MAX) || height > usize::from(u16::MAX) {
            return None;
        }
        surfaces.max_width = surfaces.max_width.max(width);
        surfaces.max_height = surfaces.max_height.max(height);
        surfaces.record(filter)?;
        if reopening {
            // Closing finalizes the old instances, and reopening records new
            // ones in the same scene. Both sets are live at the final render.
            for layer in ancestors {
                surfaces.record(layer)?;
            }
        }
        Some(surfaces)
    }

    /// Snapshot the composited prefix before opening the element's own layer.
    #[cfg(feature = "filters")]
    fn paint_filtered_backdrop(
        &mut self,
        backdrop_filter: Option<Arc<Filter>>,
        transform: Affine,
        clip: &BezPath,
    ) {
        if cfg!(feature = "multithreading") || self.backdrops.renders >= MAX_BACKDROP_RENDERS {
            return;
        }
        let Some(filter) = backdrop_filter.and_then(crate::filters::convert_filter) else {
            return;
        };
        let (width, height) = (self.render_ctx.width(), self.render_ctx.height());
        if width == 0 || height == 0 {
            return;
        }
        // Even a cropped capture needs one frame-sized target.
        let Some(frame_pixels) = pixel_count(width, height) else {
            return;
        };
        let Some(limit) = self.filter_surfaces.backdrop_limit() else {
            return;
        };
        if frame_pixels > limit.saturating_sub(self.backdrops.retained_pixels) {
            return;
        }
        let frame = RectU16::new(0, 0, width, height);
        let Some(mut region) = self.backdrop_region(&filter, transform, clip, frame) else {
            return;
        };
        let data = FilterData::new(filter, transform);
        let Some(planned) = self.plan_filter(&data, true) else {
            return;
        };
        let Some(limit) = planned.backdrop_limit() else {
            return;
        };
        self.backdrops.keep_scratch_for(width, height);
        let backdrop = self.backdrops.allocate(region, frame, limit).or_else(|| {
            if region == frame {
                return None;
            }
            region = frame;
            self.backdrops.allocate(frame, frame, limit)
        });
        let Some(mut backdrop) = backdrop else {
            return;
        };
        self.filter_surfaces = planned;

        // Vello requires a closed stack for rendering. Closing and reopening
        // keeps ancestor clips and the existing split of opacity/blend layers.
        self.unwind();
        if region == frame {
            self.render_ctx.render(&mut backdrop, &mut self.resources);
        } else {
            // Vello's rasterizer offset positions the scene in the destination;
            // it does not select a source rectangle. Render in Replace mode
            // into one reusable target and retain only the rows we will sample.
            let scratch = self.backdrops.scratch.as_mut().unwrap();
            self.render_ctx.render(&mut *scratch, &mut self.resources);
            let stride = usize::from(width);
            let x = usize::from(region.x0);
            let y = usize::from(region.y0);
            let cols = usize::from(region.width());
            for (row, dst) in backdrop.data_mut().chunks_exact_mut(cols).enumerate() {
                let start = (y + row) * stride + x;
                dst.copy_from_slice(&scratch.data()[start..start + cols]);
            }
        }
        self.rewind();

        let paint = self.render_ctx.paint().clone();
        let paint_transform = *self.render_ctx.paint_transform();
        self.render_ctx.set_transform(transform);
        self.render_ctx
            .push_layer(Some(clip), None, None, None, Some(data.filter));
        self.render_ctx.set_transform(Affine::IDENTITY);
        // The captured pixels are already in device space. The preceding
        // brush's transform belongs only to that brush.
        self.render_ctx.set_paint_transform(Affine::translate((
            f64::from(region.x0),
            f64::from(region.y0),
        )));
        self.render_ctx.set_paint(PaintType::Image(ImageBrush {
            image: ImageSource::Pixmap(Arc::new(backdrop)),
            sampler: peniko::ImageSampler::default(),
        }));
        // Keep the original fill geometry so Vello uses the same filter-layer
        // bounds and downsampling grid. The clip limits which pixels are used.
        self.render_ctx
            .fill_rect(&Rect::new(0.0, 0.0, f64::from(width), f64::from(height)));
        self.render_ctx.pop_layer();
        self.render_ctx.set_paint_transform(paint_transform);
        self.render_ctx.set_paint(paint);
    }
}

impl RenderContext for VelloCpuScenePainter {}
impl PaintScene for VelloCpuScenePainter {
    fn reset(&mut self) {
        VelloCpuScenePainter::reset(self);
    }

    fn push_layer(
        &mut self,
        blend: impl Into<BlendMode>,
        alpha: f32,
        transform: Affine,
        clip: &impl Shape,
        filter: Option<Arc<Filter>>,
        backdrop_filter: Option<Arc<Filter>>,
    ) {
        // Reserve the content filter before considering a backdrop on the
        // same push. An effect that cannot fit is omitted from the layer.
        #[cfg(feature = "filters")]
        let filter = filter
            .and_then(crate::filters::convert_filter)
            .filter(|_| cfg!(not(feature = "multithreading")))
            .and_then(|filter| {
                let data = FilterData::new(filter, transform);
                let planned = self.plan_filter(&data, false)?;
                self.backdrops.fit(planned.backdrop_limit()?)?;
                self.filter_surfaces = planned;
                Some(data)
            });

        // Without the feature there is nothing to convert a filter into, and
        // `OpenLayer` does not carry one, so the argument is simply dropped.
        #[cfg(not(feature = "filters"))]
        let _ = filter;

        let clip = clip.into_path(DEFAULT_TOLERANCE);
        #[cfg(feature = "filters")]
        self.paint_filtered_backdrop(backdrop_filter, transform, &clip);
        #[cfg(not(feature = "filters"))]
        let _ = backdrop_filter;

        let entry = OpenLayer {
            transform,
            clip: Some(clip),
            blend: Some(blend.into()),
            alpha: Some(alpha),
            #[cfg(feature = "filters")]
            filter,
        };
        self.open(entry);
    }

    fn push_clip_layer(&mut self, transform: Affine, clip: &impl Shape) {
        // A clip is a layer like any other here, recorded the same way, because
        // the snapshot has to be able to close and reopen it. `push_clip_layer`
        // is only the cheaper spelling.
        self.open(OpenLayer {
            transform,
            clip: Some(clip.into_path(DEFAULT_TOLERANCE)),
            blend: None,
            alpha: None,
            #[cfg(feature = "filters")]
            filter: None,
        });
    }

    fn pop_layer(&mut self) {
        self.render_ctx.pop_layer();
        // A caller that pops more than it pushed is already in trouble; going
        // negative here would leave the stack disagreeing with the context,
        // and the snapshot unwinds by that stack.
        self.layers.pop();
    }

    fn stroke<'a>(
        &mut self,
        style: &Stroke,
        transform: Affine,
        paint: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
    ) {
        self.render_ctx.set_transform(transform);
        self.render_ctx.set_stroke(style.clone());
        self.render_ctx
            .set_paint(anyrender_paint_to_vello_cpu_paint(
                paint.into(),
                self.image_cache.as_ref(),
            ));
        self.render_ctx
            .set_paint_transform(brush_transform.unwrap_or(Affine::IDENTITY));
        self.render_ctx
            .stroke_path(&shape.into_path(DEFAULT_TOLERANCE));
    }

    fn fill<'a>(
        &mut self,
        style: Fill,
        transform: Affine,
        paint: impl Into<PaintRef<'a>>,
        brush_transform: Option<Affine>,
        shape: &impl Shape,
    ) {
        self.render_ctx.set_transform(transform);
        self.render_ctx.set_fill_rule(style);
        self.render_ctx
            .set_paint(anyrender_paint_to_vello_cpu_paint(
                paint.into(),
                self.image_cache.as_ref(),
            ));
        self.render_ctx
            .set_paint_transform(brush_transform.unwrap_or(Affine::IDENTITY));
        self.render_ctx
            .fill_path(&shape.into_path(DEFAULT_TOLERANCE));
    }

    fn draw_glyphs<'a, 's: 'a>(
        &'a mut self,
        font: &'a FontData,
        font_size: f32,
        hint: bool,
        normalized_coords: &'a [NormalizedCoord],
        embolden: kurbo::Vec2,
        style: impl Into<StyleRef<'a>>,
        paint: impl Into<PaintRef<'a>>,
        _brush_alpha: f32,
        transform: Affine,
        glyph_transform: Option<Affine>,
        glyphs: impl Iterator<Item = anyrender::Glyph> + Clone,
    ) {
        self.render_ctx.set_transform(transform);
        self.render_ctx
            .set_paint(anyrender_paint_to_vello_cpu_paint(
                paint.into(),
                self.image_cache.as_ref(),
            ));

        let style: StyleRef<'a> = style.into();
        match style {
            StyleRef::Fill(fill) => {
                self.render_ctx.set_fill_rule(fill);
                self.render_ctx
                    .glyph_run(&mut self.resources, font)
                    .font_size(font_size)
                    .hint(hint)
                    .normalized_coords(normalized_coords)
                    .font_embolden(FontEmbolden::new(Diagonal2::new(embolden.x, embolden.y)))
                    .glyph_transform(glyph_transform.unwrap_or_default())
                    .fill_glyphs(glyphs.map(|g| vello_cpu::Glyph {
                        id: g.id,
                        x: g.x,
                        y: g.y,
                    }));
            }
            StyleRef::Stroke(stroke) => {
                self.render_ctx.set_stroke(stroke.clone());
                self.render_ctx
                    .glyph_run(&mut self.resources, font)
                    .font_size(font_size)
                    .hint(hint)
                    .normalized_coords(normalized_coords)
                    .glyph_transform(glyph_transform.unwrap_or_default())
                    .stroke_glyphs(glyphs.map(|g| vello_cpu::Glyph {
                        id: g.id,
                        x: g.x,
                        y: g.y,
                    }));
            }
        }
    }
    fn draw_box_shadow(
        &mut self,
        transform: Affine,
        rect: Rect,
        color: Color,
        radius: f64,
        std_dev: f64,
    ) {
        self.render_ctx.set_transform(transform);
        self.render_ctx.set_paint(PaintType::Solid(color));
        // vello_cpu 0.2 added `invert`, which fills outside the rect instead of
        // inside so the same primitive can draw an inset shadow. This trait
        // method is the outer-shadow path, so `false` is the existing behaviour.
        self.render_ctx
            .fill_blurred_rounded_rect(&rect, radius as f32, std_dev as f32, false);
    }
}

#[cfg(all(test, feature = "filters", not(feature = "multithreading")))]
mod tests {
    use super::*;
    use anyrender::filters::{EdgeMode, FilterEffect};
    use peniko::Mix;

    #[test]
    fn interior_backdrop_matches_full_capture_after_transformed_brush() {
        fn draw(edge_mode: EdgeMode, brush_transform: Option<Affine>) -> VelloCpuScenePainter {
            let mut scene = VelloCpuScenePainter::new(200, 100);
            scene.push_clip_layer(Affine::IDENTITY, &Rect::new(0.0, 0.0, 200.0, 100.0));
            scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::BLACK,
                None,
                &Rect::new(0.0, 0.0, 100.0, 100.0),
            );
            scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::WHITE,
                brush_transform,
                &Rect::new(100.0, 0.0, 200.0, 100.0),
            );
            scene.push_layer(
                Mix::Normal,
                1.0,
                Affine::translate((72.0, 32.0)),
                &Rect::new(0.0, 0.0, 56.0, 36.0),
                None,
                Some(Arc::new(Filter::single({
                    let mut effect = FilterEffect::blur(3.0);
                    if let FilterEffect::GaussianBlur(ref mut blur) = effect {
                        blur.edge_mode = edge_mode;
                    }
                    effect
                }))),
            );
            scene.pop_layer();
            scene.pop_layer();
            scene
        }

        let cropped = draw(EdgeMode::None, Some(Affine::translate((40.0, -12.0))));
        // Wrap requires a full capture. Neither blur reaches the frame edge.
        let full = draw(EdgeMode::Wrap, None);
        assert_eq!(cropped.backdrops.renders, 1);
        assert!(cropped.backdrops.scratch.is_some());
        assert!(cropped.backdrops.retained_pixels < 200 * 100);
        assert_eq!(full.backdrops.retained_pixels, 200 * 100);

        let cropped = cropped.finish();
        let full = full.finish();
        assert!(cropped.sample(98, 50).r > 0);
        assert!(cropped.sample(101, 50).r < 255);
        assert_eq!(cropped.data(), full.data());
    }

    #[test]
    fn backdrop_budget_counts_scratch_and_reclaims_it_for_full_capture() {
        let frame = RectU16::new(0, 0, 8, 8);
        let crop = RectU16::new(2, 2, 4, 4);
        let mut backdrops = BackdropSnapshots {
            retained_pixels: MAX_EFFECT_PIXELS - 68,
            ..BackdropSnapshots::default()
        };

        assert!(backdrops.allocate(crop, frame, MAX_EFFECT_PIXELS).is_some());
        assert!(backdrops.allocate(crop, frame, MAX_EFFECT_PIXELS).is_none());
        assert_eq!(backdrops.renders, 1);
        assert!(backdrops.allocate(frame, frame, MAX_EFFECT_PIXELS).is_some());
        assert!(backdrops.scratch.is_none());
        assert_eq!(backdrops.retained_pixels, MAX_EFFECT_PIXELS);
        assert!(backdrops.allocate(frame, frame, MAX_EFFECT_PIXELS).is_none());
        assert_eq!(backdrops.renders, 2);
    }
}
