//! Exact scalar CPU reference implementation of `TILE_RASTER_WGSL` and `TILE_PRESENT_WGSL`
//! for pixel-diff verification against Apple Metal and direct Apple9 GPU executors.

use crate::{PresentUniforms, TILE_SIZE, TileCoord, TileExecutor, TilePrimitive, TileUniforms};
use rustc_hash::FxHashMap;

/// Reference CPU executor matching `tile_raster.wgsl` and `tile_present.wgsl`.
#[derive(Debug)]
pub struct CpuRefExecutor {
    tiles: FxHashMap<TileCoord, Vec<u32>>,
    surface: Vec<u32>,
    surface_width: u32,
    surface_height: u32,
}

impl CpuRefExecutor {
    pub fn new(surface_width: u32, surface_height: u32) -> Self {
        Self {
            tiles: FxHashMap::default(),
            surface: vec![0; (surface_width * surface_height) as usize],
            surface_width,
            surface_height,
        }
    }

    pub fn surface_pixels(&self) -> &[u32] {
        &self.surface
    }

    pub fn surface_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.surface.len() * 4);
        for &px in &self.surface {
            out.extend_from_slice(&px.to_le_bytes());
        }
        out
    }

    pub fn surface_size(&self) -> (u32, u32) {
        (self.surface_width, self.surface_height)
    }
}

fn unpack_rgba_be(c: u32) -> [f32; 4] {
    [
        ((c >> 24) & 255) as f32 / 255.0,
        ((c >> 16) & 255) as f32 / 255.0,
        ((c >> 8) & 255) as f32 / 255.0,
        (c & 255) as f32 / 255.0,
    ]
}

fn unpack_rgba_le(c: u32) -> [f32; 4] {
    [
        (c & 255) as f32 / 255.0,
        ((c >> 8) & 255) as f32 / 255.0,
        ((c >> 16) & 255) as f32 / 255.0,
        ((c >> 24) & 255) as f32 / 255.0,
    ]
}

fn unpack_bgra(c: u32) -> [f32; 4] {
    [
        ((c >> 16) & 255) as f32 / 255.0,
        ((c >> 8) & 255) as f32 / 255.0,
        (c & 255) as f32 / 255.0,
        ((c >> 24) & 255) as f32 / 255.0,
    ]
}

fn pack_bgra(c: [f32; 4]) -> u32 {
    let b = (c[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    let g = (c[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    let r = (c[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    let a = (c[3] * 255.0 + 0.5).clamp(0.0, 255.0) as u32;
    b | (g << 8) | (r << 16) | (a << 24)
}

fn sdf_rounded_rect(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, radius: f32) -> f32 {
    let r = radius.min(hx.min(hy));
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    let mx = qx.max(0.0);
    let my = qy.max(0.0);
    (mx * mx + my * my).sqrt() + qx.max(qy).min(0.0) - r
}

fn blend_over(dst: [f32; 4], src: [f32; 4], cov: f32) -> [f32; 4] {
    let sa = src[3] * cov;
    let inv = 1.0 - sa;
    [
        src[0] * sa + dst[0] * inv,
        src[1] * sa + dst[1] * inv,
        src[2] * sa + dst[2] * inv,
        sa + dst[3] * inv,
    ]
}

impl TileExecutor for CpuRefExecutor {
    type Error = core::convert::Infallible;

    fn raster_tile(
        &mut self,
        coord: TileCoord,
        uniforms: &TileUniforms,
        primitives: &[TilePrimitive],
        atlas_data: &[u32],
    ) -> Result<(), Self::Error> {
        let buf = self
            .tiles
            .entry(coord)
            .or_insert_with(|| vec![0u32; (TILE_SIZE * TILE_SIZE) as usize]);
        let clear = unpack_bgra(uniforms.clear_bgra);
        let w = uniforms.tile_width as usize;
        let h = uniforms.tile_height as usize;

        // Split primitive stream at BACKDROP_BLUR barriers to match the GPU multi-pass path.
        let mut cursor = 0usize;
        let mut preserve = uniforms.preserve_dst != 0;
        while cursor <= primitives.len() {
            let next_blur = primitives[cursor..]
                .iter()
                .position(|p| p.kind == crate::prim_kind::BACKDROP_BLUR)
                .map(|rel| cursor + rel);
            let seg_end = next_blur.unwrap_or(primitives.len());
            let seg = &primitives[cursor..seg_end];

            if !preserve || !seg.is_empty() {
                for y in 0..h {
                    let py = uniforms.origin_y + y as f32 + 0.5;
                    let row = y * w;
                    for x in 0..w {
                        let px = uniforms.origin_x + x as f32 + 0.5;
                        let mut color = if preserve {
                            unpack_bgra(buf[row + x])
                        } else {
                            clear
                        };
                        for prim in seg {
                            if prim.kind == 4 && prim.atlas_w > 0 && prim.atlas_h > 0 {
                                if px >= prim.x
                                    && px < prim.x + prim.w
                                    && py >= prim.y
                                    && py < prim.y + prim.h
                                {
                                    let u = ((px - prim.x) / prim.w.max(1.0)).clamp(0.0, 0.999999);
                                    let v = ((py - prim.y) / prim.h.max(1.0)).clamp(0.0, 0.999999);
                                    let sx = (u * prim.atlas_w as f32) as u32;
                                    let sy = (v * prim.atlas_h as f32) as u32;
                                    let idx = (prim.atlas_offset + sy * prim.atlas_w + sx) as usize;
                                    if let Some(&packed) = atlas_data.get(idx) {
                                        let alpha_mul = (prim.color_rgba & 255) as f32 / 255.0;
                                        color =
                                            blend_over(color, unpack_rgba_le(packed), alpha_mul);
                                    }
                                }
                                continue;
                            }
                            if prim.kind == 3 && prim.atlas_w > 0 && prim.atlas_h > 0 {
                                if px >= prim.x
                                    && px < prim.x + prim.w
                                    && py >= prim.y
                                    && py < prim.y + prim.h
                                {
                                    let u = ((px - prim.x) / prim.w.max(1.0)).clamp(0.0, 0.999999);
                                    let v = ((py - prim.y) / prim.h.max(1.0)).clamp(0.0, 0.999999);
                                    let sx = (u * prim.atlas_w as f32) as u32;
                                    let sy = (v * prim.atlas_h as f32) as u32;
                                    let byte_idx = prim.atlas_offset + sy * prim.atlas_w + sx;
                                    if let Some(&word) = atlas_data.get((byte_idx >> 2) as usize) {
                                        let cov =
                                            ((word >> ((byte_idx & 3) * 8)) & 255) as f32 / 255.0;
                                        if cov > 0.0 {
                                            color = blend_over(
                                                color,
                                                unpack_rgba_be(prim.color_rgba),
                                                cov,
                                            );
                                        }
                                    }
                                }
                                continue;
                            }
                            let hx = prim.w * 0.5;
                            let hy = prim.h * 0.5;
                            let cx = prim.x + hx;
                            let cy = prim.y + hy;
                            let dist = sdf_rounded_rect(px, py, cx, cy, hx, hy, prim.radius);
                            let cov = match prim.kind {
                                0 | 3 => (0.5 - dist).clamp(0.0, 1.0),
                                1 => {
                                    let half_stroke = (prim.extra0 * 0.5).max(0.5);
                                    let ring = dist.abs() - half_stroke;
                                    (0.5 - ring).clamp(0.0, 1.0)
                                }
                                2 => {
                                    let blur = prim.extra0.max(1.0);
                                    (0.5 - dist / (blur * 2.0)).clamp(0.0, 1.0)
                                }
                                _ => 0.0,
                            };
                            if cov > 0.0 {
                                color = blend_over(color, unpack_rgba_be(prim.color_rgba), cov);
                            }
                        }
                        buf[row + x] = pack_bgra(color);
                    }
                }
            }
            preserve = true;

            let Some(blur_idx) = next_blur else {
                break;
            };
            let bp = primitives[blur_idx];
            let src = buf.clone();
            let sigma = bp.extra0.clamp(0.5, 32.0);
            let step = (sigma * 0.5).ceil().max(1.0) as i32;
            let inv_two_sigma2 = 0.5 / (sigma * sigma);
            let max_x = w as i32 - 1;
            let max_y = h as i32 - 1;
            let hx = bp.w * 0.5;
            let hy = bp.h * 0.5;
            let cx = bp.x + hx;
            let cy = bp.y + hy;
            for y in 0..h {
                let py = uniforms.origin_y + y as f32 + 0.5;
                let row = y * w;
                for x in 0..w {
                    let px = uniforms.origin_x + x as f32 + 0.5;
                    let dist = sdf_rounded_rect(px, py, cx, cy, hx, hy, bp.radius);
                    let cov = (0.5 - dist).clamp(0.0, 1.0);
                    if cov <= 0.0 {
                        continue;
                    }
                    let mut acc = [0.0f32; 4];
                    let mut wsum = 0.0f32;
                    for dy in -3..=3 {
                        let oy = dy * step;
                        let sy = (y as i32 + oy).clamp(0, max_y) as usize;
                        let srow = sy * w;
                        for dx in -3..=3 {
                            let ox = dx * step;
                            let sx = (x as i32 + ox).clamp(0, max_x) as usize;
                            let d2 = (ox * ox + oy * oy) as f32;
                            let wt = (-d2 * inv_two_sigma2).exp();
                            let c = unpack_bgra(src[srow + sx]);
                            for ch in 0..4 {
                                acc[ch] += c[ch] * wt;
                            }
                            wsum += wt;
                        }
                    }
                    let orig = unpack_bgra(src[row + x]);
                    let inv_w = 1.0 / wsum.max(1e-5);
                    let mut out = [0.0f32; 4];
                    for ch in 0..4 {
                        let blurred = acc[ch] * inv_w;
                        out[ch] = orig[ch] * (1.0 - cov) + blurred * cov;
                    }
                    buf[row + x] = pack_bgra(out);
                }
            }
            cursor = blur_idx + 1;
        }
        Ok(())
    }

    fn evict_tile(&mut self, coord: TileCoord) {
        self.tiles.remove(&coord);
    }

    fn present_tiles(&mut self, tiles: &[(TileCoord, PresentUniforms)]) -> Result<(), Self::Error> {
        for (coord, u) in tiles {
            let Some(tile_buf) = self.tiles.get(coord) else {
                continue;
            };
            for y in 0..u.tile_size {
                let dst_y = u.tile_origin_y + y as i32 - u.scroll_y;
                if dst_y < 0 || dst_y as u32 >= u.surface_height {
                    continue;
                }
                let src_row = (y * u.tile_size) as usize;
                let dst_row = (dst_y as u32 * u.surface_stride_px) as usize;
                for x in 0..u.tile_size {
                    let dst_x = u.tile_origin_x + x as i32 - u.scroll_x;
                    if dst_x < 0 || dst_x as u32 >= u.surface_width {
                        continue;
                    }
                    self.surface[dst_row + dst_x as usize] = tile_buf[src_row + x as usize];
                }
            }
        }
        Ok(())
    }
}

/// Summary of BGRA8 pixel diff between two executors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PixelDiff {
    pub total_pixels: usize,
    pub mismatched_pixels: usize,
    pub max_channel_diff: u8,
}

/// Compare two equal-length BGRA8 buffers channel by channel.
pub fn diff_bgra8(a: &[u8], b: &[u8]) -> PixelDiff {
    let pixels = a.len().min(b.len()) / 4;
    let mut mismatched = 0usize;
    let mut max_diff = 0u8;
    for i in 0..pixels {
        let base = i * 4;
        let mut px_diff = 0u8;
        for c in 0..4 {
            let d = a[base + c].abs_diff(b[base + c]);
            px_diff = px_diff.max(d);
        }
        if px_diff > 0 {
            mismatched += 1;
            max_diff = max_diff.max(px_diff);
        }
    }
    PixelDiff {
        total_pixels: pixels,
        mismatched_pixels: mismatched,
        max_channel_diff: max_diff,
    }
}
