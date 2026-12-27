// 512x512 tile compute rasterizer (WGSL -> ps-codegen Apple9 / WebGPU).
// Output pixels are packed BGRA8 (0xAARRGGBB in little-endian u32) to match macOS IOSurface.

struct TileUniforms {
    origin_x: f32,
    origin_y: f32,
    tile_width: u32,
    tile_height: u32,
    prim_start: u32,
    prim_count: u32,
    clear_bgra: u32,
    preserve_dst: u32,
}

// Kind values:
// 0 = filled rect / rounded rect
// 1 = stroked rounded rect (stroke_width in extra0)
// 2 = box shadow (std_dev in extra0)
// 3 = glyph R8 alpha mask (byte offset in atlas_offset, dimensions atlas_w x atlas_h)
// 4 = RGBA8 image quad (u32 word offset in atlas_offset, dimensions atlas_w x atlas_h)
struct TilePrimitive {
    kind: u32,
    color_rgba: u32,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    extra0: f32,
    atlas_offset: u32,
    atlas_w: u32,
    atlas_h: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> uniforms: TileUniforms;
@group(0) @binding(1) var<storage, read> primitives: array<TilePrimitive>;
@group(0) @binding(2) var<storage, read_write> tile_pixels: array<u32>;
@group(0) @binding(3) var<storage, read> atlas_data: array<u32>;

fn unpack_rgba_be(c: u32) -> vec4<f32> {
    let r = f32((c >> 24u) & 255u) / 255.0;
    let g = f32((c >> 16u) & 255u) / 255.0;
    let b = f32((c >> 8u) & 255u) / 255.0;
    let a = f32(c & 255u) / 255.0;
    return vec4<f32>(r, g, b, a);
}

fn unpack_rgba_le(c: u32) -> vec4<f32> {
    let r = f32(c & 255u) / 255.0;
    let g = f32((c >> 8u) & 255u) / 255.0;
    let b = f32((c >> 16u) & 255u) / 255.0;
    let a = f32((c >> 24u) & 255u) / 255.0;
    return vec4<f32>(r, g, b, a);
}

fn unpack_bgra(c: u32) -> vec4<f32> {
    let b = f32(c & 255u) / 255.0;
    let g = f32((c >> 8u) & 255u) / 255.0;
    let r = f32((c >> 16u) & 255u) / 255.0;
    let a = f32((c >> 24u) & 255u) / 255.0;
    return vec4<f32>(r, g, b, a);
}

fn pack_bgra(c: vec4<f32>) -> u32 {
    let b = u32(clamp(c.b * 255.0 + 0.5, 0.0, 255.0));
    let g = u32(clamp(c.g * 255.0 + 0.5, 0.0, 255.0));
    let r = u32(clamp(c.r * 255.0 + 0.5, 0.0, 255.0));
    let a = u32(clamp(c.a * 255.0 + 0.5, 0.0, 255.0));
    return b | (g << 8u) | (r << 16u) | (a << 24u);
}

fn sdf_rounded_rect(p: vec2<f32>, center: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let r = min(radius, min(half_size.x, half_size.y));
    let q = abs(p - center) - (half_size - vec2<f32>(r, r));
    return length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn blend_over(dst: vec4<f32>, src: vec4<f32>, coverage: f32) -> vec4<f32> {
    let sa = src.a * coverage;
    let inv = 1.0 - sa;
    let out_rgb = src.rgb * sa + dst.rgb * inv;
    let out_a = sa + dst.a * inv;
    return vec4<f32>(out_rgb, out_a);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= uniforms.tile_width || gid.y >= uniforms.tile_height) {
        return;
    }

    let px = vec2<f32>(
        uniforms.origin_x + f32(gid.x) + 0.5,
        uniforms.origin_y + f32(gid.y) + 0.5,
    );

    let idx = gid.y * uniforms.tile_width + gid.x;
    var color = unpack_bgra(uniforms.clear_bgra);
    if (uniforms.preserve_dst != 0u) {
        color = unpack_bgra(tile_pixels[idx]);
    }
    let end = uniforms.prim_start + uniforms.prim_count;

    for (var i = uniforms.prim_start; i < end; i = i + 1u) {
        let prim = primitives[i];

        if (prim.kind == 4u && prim.atlas_w > 0u && prim.atlas_h > 0u) {
            if (px.x >= prim.x && px.x < prim.x + prim.w && px.y >= prim.y && px.y < prim.y + prim.h) {
                let u = clamp((px.x - prim.x) / max(prim.w, 1.0), 0.0, 0.999999);
                let v = clamp((px.y - prim.y) / max(prim.h, 1.0), 0.0, 0.999999);
                let sx = u32(u * f32(prim.atlas_w));
                let sy = u32(v * f32(prim.atlas_h));
                let packed = atlas_data[prim.atlas_offset + sy * prim.atlas_w + sx];
                let src = unpack_rgba_le(packed);
                let alpha_mul = f32(prim.color_rgba & 255u) / 255.0;
                color = blend_over(color, src, alpha_mul);
            }
            continue;
        }

        if (prim.kind == 3u && prim.atlas_w > 0u && prim.atlas_h > 0u) {
            if (px.x >= prim.x && px.x < prim.x + prim.w && px.y >= prim.y && px.y < prim.y + prim.h) {
                let u = clamp((px.x - prim.x) / max(prim.w, 1.0), 0.0, 0.999999);
                let v = clamp((px.y - prim.y) / max(prim.h, 1.0), 0.0, 0.999999);
                let sx = u32(u * f32(prim.atlas_w));
                let sy = u32(v * f32(prim.atlas_h));
                let byte_idx = prim.atlas_offset + sy * prim.atlas_w + sx;
                let word = atlas_data[byte_idx >> 2u];
                let cov = f32((word >> ((byte_idx & 3u) * 8u)) & 255u) / 255.0;
                if (cov > 0.0) {
                    let src = unpack_rgba_be(prim.color_rgba);
                    color = blend_over(color, src, cov);
                }
            }
            continue;
        }

        let half_size = vec2<f32>(prim.w * 0.5, prim.h * 0.5);
        let center = vec2<f32>(prim.x + half_size.x, prim.y + half_size.y);
        let dist = sdf_rounded_rect(px, center, half_size, prim.radius);

        var cov = 0.0;
        if (prim.kind == 0u || prim.kind == 3u) {
            cov = clamp(0.5 - dist, 0.0, 1.0);
        } else if (prim.kind == 1u) {
            let half_stroke = max(prim.extra0 * 0.5, 0.5);
            let ring = abs(dist) - half_stroke;
            cov = clamp(0.5 - ring, 0.0, 1.0);
        } else if (prim.kind == 2u) {
            let blur = max(prim.extra0, 1.0);
            cov = clamp(0.5 - dist / (blur * 2.0), 0.0, 1.0);
        }

        if (cov > 0.0) {
            let src = unpack_rgba_be(prim.color_rgba);
            color = blend_over(color, src, cov);
        }
    }

    tile_pixels[idx] = pack_bgra(color);
}
