//! Compact scanline glyph outline rasterizer backed by `skrifa`.
//! Produces R8 alpha masks cached by `(font_blob_id, glyph_id, font_size_quarter_px)`
//! for `TileScene::draw_glyphs` -> `tile_raster.wgsl` (`prim_kind::GLYPH_MASK`).

use rustc_hash::FxHashMap;
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::{FontRef, GlyphId, MetadataProvider};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GlyphKey {
    blob_id: u64,
    font_index: u32,
    glyph_id: u32,
    size_q4: u32,
}

/// Rasterized R8 glyph mask with bearing offsets relative to the glyph baseline origin.
#[derive(Clone, Debug)]
pub struct RasterizedGlyph {
    pub width: u32,
    pub height: u32,
    pub bearing_x: f32,
    pub bearing_y: f32,
    pub alpha: Vec<u8>,
}

/// Per-scene glyph outline rasterization cache.
#[derive(Clone, Debug, Default)]
pub struct GlyphRasterCache {
    entries: FxHashMap<GlyphKey, Option<RasterizedGlyph>>,
}

impl GlyphRasterCache {
    pub fn rasterize(
        &mut self,
        blob_id: u64,
        font_bytes: &[u8],
        font_index: u32,
        glyph_id: u32,
        font_size: f32,
    ) -> Option<&RasterizedGlyph> {
        let size_q4 = (font_size.clamp(1.0, 512.0) * 4.0 + 0.5) as u32;
        let key = GlyphKey {
            blob_id,
            font_index,
            glyph_id,
            size_q4,
        };
        let entry = self.entries.entry(key).or_insert_with(|| {
            rasterize_outline(font_bytes, font_index, glyph_id, size_q4 as f32 * 0.25)
        });
        entry.as_ref()
    }
}

struct EdgeCollector {
    edges: Vec<(f32, f32, f32, f32)>,
    start: (f32, f32),
    cur: (f32, f32),
    has_cur: bool,
}

impl EdgeCollector {
    fn new() -> Self {
        Self {
            edges: Vec::new(),
            start: (0.0, 0.0),
            cur: (0.0, 0.0),
            has_cur: false,
        }
    }

    fn push_seg(&mut self, x0: f32, y0: f32, x1: f32, y1: f32) {
        if (y0 - y1).abs() > 1e-5 {
            self.edges.push((x0, y0, x1, y1));
        }
    }
}

impl OutlinePen for EdgeCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        self.start = (x, -y);
        self.cur = (x, -y);
        self.has_cur = true;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let next = (x, -y);
        if self.has_cur {
            self.push_seg(self.cur.0, self.cur.1, next.0, next.1);
        }
        self.cur = next;
    }

    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        let (x0, y0) = self.cur;
        let (cx, cy) = (cx0, -cy0);
        let (x2, y2) = (x, -y);
        const STEPS: usize = 6;
        let mut px = x0;
        let mut py = y0;
        for i in 1..=STEPS {
            let t = i as f32 / STEPS as f32;
            let mt = 1.0 - t;
            let nx = mt * mt * x0 + 2.0 * mt * t * cx + t * t * x2;
            let ny = mt * mt * y0 + 2.0 * mt * t * cy + t * t * y2;
            self.push_seg(px, py, nx, ny);
            px = nx;
            py = ny;
        }
        self.cur = (x2, y2);
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        let (x0, y0) = self.cur;
        let (c0x, c0y) = (cx0, -cy0);
        let (c1x, c1y) = (cx1, -cy1);
        let (x3, y3) = (x, -y);
        const STEPS: usize = 8;
        let mut px = x0;
        let mut py = y0;
        for i in 1..=STEPS {
            let t = i as f32 / STEPS as f32;
            let mt = 1.0 - t;
            let nx = mt * mt * mt * x0
                + 3.0 * mt * mt * t * c0x
                + 3.0 * mt * t * t * c1x
                + t * t * t * x3;
            let ny = mt * mt * mt * y0
                + 3.0 * mt * mt * t * c0y
                + 3.0 * mt * t * t * c1y
                + t * t * t * y3;
            self.push_seg(px, py, nx, ny);
            px = nx;
            py = ny;
        }
        self.cur = (x3, y3);
    }

    fn close(&mut self) {
        if self.has_cur {
            self.push_seg(self.cur.0, self.cur.1, self.start.0, self.start.1);
            self.cur = self.start;
        }
    }
}

fn rasterize_outline(
    font_bytes: &[u8],
    font_index: u32,
    glyph_id: u32,
    font_size: f32,
) -> Option<RasterizedGlyph> {
    let font = FontRef::from_index(font_bytes, font_index).ok()?;
    let outline = font.outline_glyphs().get(GlyphId::new(glyph_id))?;
    let mut pen = EdgeCollector::new();
    let settings = DrawSettings::unhinted(Size::new(font_size), LocationRef::default());
    outline.draw(settings, &mut pen).ok()?;
    if pen.edges.is_empty() {
        return None;
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x0, y0, x1, y1) in &pen.edges {
        min_x = min_x.min(x0).min(x1);
        min_y = min_y.min(y0).min(y1);
        max_x = max_x.max(x0).max(x1);
        max_y = max_y.max(y0).max(y1);
    }

    let x0 = min_x.floor() as i32 - 1;
    let y0 = min_y.floor() as i32 - 1;
    let x1 = max_x.ceil() as i32 + 1;
    let y1 = max_y.ceil() as i32 + 1;
    let w = (x1 - x0).clamp(1, 256) as u32;
    let h = (y1 - y0).clamp(1, 256) as u32;

    // 4x4 supersampled non-zero winding coverage per pixel.
    let mut alpha = vec![0u8; (w * h) as usize];
    let mut crossings = Vec::with_capacity(16);

    for py in 0..h {
        let base_y = y0 as f32 + py as f32;
        let row_offset = (py * w) as usize;
        for sy in 0..4 {
            let sample_y = base_y + (sy as f32 + 0.5) * 0.25;
            crossings.clear();
            for &(ex0, ey0, ex1, ey1) in &pen.edges {
                let (ymin, ymax, dir) = if ey0 < ey1 {
                    (ey0, ey1, 1i32)
                } else {
                    (ey1, ey0, -1i32)
                };
                if sample_y >= ymin && sample_y < ymax {
                    let t = (sample_y - ey0) / (ey1 - ey0);
                    let ix = ex0 + t * (ex1 - ex0);
                    crossings.push((ix, dir));
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
            for px in 0..w {
                let base_x = x0 as f32 + px as f32;
                let mut hits = 0u32;
                for sx in 0..4 {
                    let sample_x = base_x + (sx as f32 + 0.5) * 0.25;
                    let mut winding = 0i32;
                    for &(ix, dir) in &crossings {
                        if ix <= sample_x {
                            winding += dir;
                        } else {
                            break;
                        }
                    }
                    if winding != 0 {
                        hits += 1;
                    }
                }
                if hits > 0 {
                    let cell = &mut alpha[row_offset + px as usize];
                    *cell = cell.saturating_add((hits * 16).min(255) as u8);
                }
            }
        }
    }

    Some(RasterizedGlyph {
        width: w,
        height: h,
        bearing_x: x0 as f32,
        bearing_y: y0 as f32,
        alpha,
    })
}
/// Rasterize an arbitrary 2D `kurbo::Shape` (SVG icons, circles, triangles, `BezPath`)
/// in device space into a 4x4 supersampled R8 alpha mask.
pub fn rasterize_shape_fill(
    shape: &impl kurbo::Shape,
    transform: kurbo::Affine,
    fill_rule: peniko::Fill,
) -> Option<RasterizedGlyph> {
    let mut pen = EdgeCollector::new();
    for el in shape.path_elements(0.25) {
        match el {
            kurbo::PathEl::MoveTo(p) => {
                let q = transform * p;
                pen.start = (q.x as f32, q.y as f32);
                pen.cur = pen.start;
                pen.has_cur = true;
            }
            kurbo::PathEl::LineTo(p) => {
                let q = transform * p;
                let next = (q.x as f32, q.y as f32);
                if pen.has_cur {
                    pen.push_seg(pen.cur.0, pen.cur.1, next.0, next.1);
                }
                pen.cur = next;
            }
            kurbo::PathEl::QuadTo(c, p) => {
                let qc = transform * c;
                let qp = transform * p;
                let (x0, y0) = pen.cur;
                let (cx, cy) = (qc.x as f32, qc.y as f32);
                let (x2, y2) = (qp.x as f32, qp.y as f32);
                const STEPS: usize = 6;
                let (mut px, mut py) = (x0, y0);
                for i in 1..=STEPS {
                    let t = i as f32 / STEPS as f32;
                    let mt = 1.0 - t;
                    let nx = mt * mt * x0 + 2.0 * mt * t * cx + t * t * x2;
                    let ny = mt * mt * y0 + 2.0 * mt * t * cy + t * t * y2;
                    pen.push_seg(px, py, nx, ny);
                    px = nx;
                    py = ny;
                }
                pen.cur = (x2, y2);
            }
            kurbo::PathEl::CurveTo(c0, c1, p) => {
                let qc0 = transform * c0;
                let qc1 = transform * c1;
                let qp = transform * p;
                let (x0, y0) = pen.cur;
                let (c0x, c0y) = (qc0.x as f32, qc0.y as f32);
                let (c1x, c1y) = (qc1.x as f32, qc1.y as f32);
                let (x3, y3) = (qp.x as f32, qp.y as f32);
                const STEPS: usize = 8;
                let (mut px, mut py) = (x0, y0);
                for i in 1..=STEPS {
                    let t = i as f32 / STEPS as f32;
                    let mt = 1.0 - t;
                    let nx = mt * mt * mt * x0
                        + 3.0 * mt * mt * t * c0x
                        + 3.0 * mt * t * t * c1x
                        + t * t * t * x3;
                    let ny = mt * mt * mt * y0
                        + 3.0 * mt * mt * t * c0y
                        + 3.0 * mt * t * t * c1y
                        + t * t * t * y3;
                    pen.push_seg(px, py, nx, ny);
                    px = nx;
                    py = ny;
                }
                pen.cur = (x3, y3);
            }
            kurbo::PathEl::ClosePath => pen.close(),
        }
    }
    if pen.edges.is_empty() {
        return None;
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x0, y0, x1, y1) in &pen.edges {
        min_x = min_x.min(x0).min(x1);
        min_y = min_y.min(y0).min(y1);
        max_x = max_x.max(x0).max(x1);
        max_y = max_y.max(y0).max(y1);
    }

    let x0 = min_x.floor() as i32 - 1;
    let y0 = min_y.floor() as i32 - 1;
    let x1 = max_x.ceil() as i32 + 1;
    let y1 = max_y.ceil() as i32 + 1;
    let w_i32 = x1 - x0;
    let h_i32 = y1 - y0;
    if w_i32 <= 0 || h_i32 <= 0 || w_i32 > 512 || h_i32 > 512 {
        return None;
    }
    let w = w_i32 as u32;
    let h = h_i32 as u32;

    let even_odd = matches!(fill_rule, peniko::Fill::EvenOdd);
    let mut alpha = vec![0u8; (w * h) as usize];
    let mut crossings = Vec::with_capacity(16);

    for py in 0..h {
        let base_y = y0 as f32 + py as f32;
        let row_offset = (py * w) as usize;
        for sy in 0..4 {
            let sample_y = base_y + (sy as f32 + 0.5) * 0.25;
            crossings.clear();
            for &(ex0, ey0, ex1, ey1) in &pen.edges {
                let (ymin, ymax, dir) = if ey0 < ey1 {
                    (ey0, ey1, 1i32)
                } else {
                    (ey1, ey0, -1i32)
                };
                if sample_y >= ymin && sample_y < ymax {
                    let t = (sample_y - ey0) / (ey1 - ey0);
                    let ix = ex0 + t * (ex1 - ex0);
                    crossings.push((ix, dir));
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
            for px in 0..w {
                let base_x = x0 as f32 + px as f32;
                let mut hits = 0u32;
                for sx in 0..4 {
                    let sample_x = base_x + (sx as f32 + 0.5) * 0.25;
                    let mut winding = 0i32;
                    for &(ix, dir) in &crossings {
                        if ix <= sample_x {
                            winding += dir;
                        } else {
                            break;
                        }
                    }
                    let inside = if even_odd {
                        (winding & 1) != 0
                    } else {
                        winding != 0
                    };
                    if inside {
                        hits += 1;
                    }
                }
                if hits > 0 {
                    let cell = &mut alpha[row_offset + px as usize];
                    *cell = cell.saturating_add((hits * 16).min(255) as u8);
                }
            }
        }
    }

    Some(RasterizedGlyph {
        width: w,
        height: h,
        bearing_x: x0 as f32,
        bearing_y: y0 as f32,
        alpha,
    })
}

/// Rasterize an arbitrary stroked 2D `kurbo::Shape` (e.g. Back/Forward/Reload SVG icons)
/// in device space into an antialiased R8 alpha mask via point-to-segment distance.
pub fn rasterize_shape_stroke(
    shape: &impl kurbo::Shape,
    transform: kurbo::Affine,
    stroke_width: f64,
) -> Option<RasterizedGlyph> {
    let mut segs: Vec<(f32, f32, f32, f32)> = Vec::new();
    let mut start = (0.0f32, 0.0f32);
    let mut cur = (0.0f32, 0.0f32);
    let mut has_cur = false;

    for el in shape.path_elements(0.25) {
        match el {
            kurbo::PathEl::MoveTo(p) => {
                let q = transform * p;
                start = (q.x as f32, q.y as f32);
                cur = start;
                has_cur = true;
            }
            kurbo::PathEl::LineTo(p) => {
                let q = transform * p;
                let next = (q.x as f32, q.y as f32);
                if has_cur {
                    segs.push((cur.0, cur.1, next.0, next.1));
                }
                cur = next;
            }
            kurbo::PathEl::QuadTo(c, p) => {
                let qc = transform * c;
                let qp = transform * p;
                let (x0, y0) = cur;
                let (cx, cy) = (qc.x as f32, qc.y as f32);
                let (x2, y2) = (qp.x as f32, qp.y as f32);
                const STEPS: usize = 6;
                let (mut px, mut py) = (x0, y0);
                for i in 1..=STEPS {
                    let t = i as f32 / STEPS as f32;
                    let mt = 1.0 - t;
                    let nx = mt * mt * x0 + 2.0 * mt * t * cx + t * t * x2;
                    let ny = mt * mt * y0 + 2.0 * mt * t * cy + t * t * y2;
                    segs.push((px, py, nx, ny));
                    px = nx;
                    py = ny;
                }
                cur = (x2, y2);
            }
            kurbo::PathEl::CurveTo(c0, c1, p) => {
                let qc0 = transform * c0;
                let qc1 = transform * c1;
                let qp = transform * p;
                let (x0, y0) = cur;
                let (c0x, c0y) = (qc0.x as f32, qc0.y as f32);
                let (c1x, c1y) = (qc1.x as f32, qc1.y as f32);
                let (x3, y3) = (qp.x as f32, qp.y as f32);
                const STEPS: usize = 8;
                let (mut px, mut py) = (x0, y0);
                for i in 1..=STEPS {
                    let t = i as f32 / STEPS as f32;
                    let mt = 1.0 - t;
                    let nx = mt * mt * mt * x0
                        + 3.0 * mt * mt * t * c0x
                        + 3.0 * mt * t * t * c1x
                        + t * t * t * x3;
                    let ny = mt * mt * mt * y0
                        + 3.0 * mt * mt * t * c0y
                        + 3.0 * mt * t * t * c1y
                        + t * t * t * y3;
                    segs.push((px, py, nx, ny));
                    px = nx;
                    py = ny;
                }
                cur = (x3, y3);
            }
            kurbo::PathEl::ClosePath => {
                if has_cur {
                    segs.push((cur.0, cur.1, start.0, start.1));
                    cur = start;
                }
            }
        }
    }
    if segs.is_empty() {
        return None;
    }

    let [a, b, c, d, _, _] = transform.as_coeffs();
    let scale = ((a * a + b * b).sqrt() + (c * c + d * d).sqrt()) * 0.5;
    let half_w = ((stroke_width * scale.max(1.0)) as f32 * 0.5).max(0.5);
    let pad = half_w.ceil() as i32 + 1;

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x0, y0, x1, y1) in &segs {
        min_x = min_x.min(x0).min(x1);
        min_y = min_y.min(y0).min(y1);
        max_x = max_x.max(x0).max(x1);
        max_y = max_y.max(y0).max(y1);
    }

    let x0 = min_x.floor() as i32 - pad;
    let y0 = min_y.floor() as i32 - pad;
    let x1 = max_x.ceil() as i32 + pad;
    let y1 = max_y.ceil() as i32 + pad;
    let w_i32 = x1 - x0;
    let h_i32 = y1 - y0;
    if w_i32 <= 0 || h_i32 <= 0 || w_i32 > 512 || h_i32 > 512 {
        return None;
    }
    let w = w_i32 as u32;
    let h = h_i32 as u32;
    let mut alpha = vec![0u8; (w * h) as usize];

    for py in 0..h {
        let cy = y0 as f32 + py as f32 + 0.5;
        let row = (py * w) as usize;
        for px in 0..w {
            let cx = x0 as f32 + px as f32 + 0.5;
            let mut min_d2 = f32::INFINITY;
            for &(sx0, sy0, sx1, sy1) in &segs {
                let dx = sx1 - sx0;
                let dy = sy1 - sy0;
                let len2 = dx * dx + dy * dy;
                let t = if len2 > 1e-6 {
                    (((cx - sx0) * dx + (cy - sy0) * dy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let qx = sx0 + t * dx - cx;
                let qy = sy0 + t * dy - cy;
                let d2 = qx * qx + qy * qy;
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            let cov = (half_w + 0.5 - min_d2.sqrt()).clamp(0.0, 1.0);
            if cov > 0.0 {
                alpha[row + px as usize] = (cov * 255.0 + 0.5).min(255.0) as u8;
            }
        }
    }

    Some(RasterizedGlyph {
        width: w,
        height: h,
        bearing_x: x0 as f32,
        bearing_y: y0 as f32,
        alpha,
    })
}
