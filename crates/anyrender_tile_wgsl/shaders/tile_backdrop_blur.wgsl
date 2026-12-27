// Frosted-glass backdrop blur pass (CSS `backdrop-filter: blur(sigma)`) over a 512x512 tile.
// Reads accumulated backdrop pixels from `src_pixels`, applies a Gaussian blur inside the
// glass panel's rounded-rect SDF, and writes blended result to `dst_pixels`.

struct BlurUniforms {
    origin_x: f32,
    origin_y: f32,
    tile_width: u32,
    tile_height: u32,
    rect_x: f32,
    rect_y: f32,
    rect_w: f32,
    rect_h: f32,
    radius: f32,
    std_dev: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> uniforms: BlurUniforms;
@group(0) @binding(1) var<storage, read> src_pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_pixels: array<u32>;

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

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= uniforms.tile_width || gid.y >= uniforms.tile_height) {
        return;
    }

    let px = vec2<f32>(
        uniforms.origin_x + f32(gid.x) + 0.5,
        uniforms.origin_y + f32(gid.y) + 0.5,
    );
    let half_size = vec2<f32>(uniforms.rect_w * 0.5, uniforms.rect_h * 0.5);
    let center = vec2<f32>(uniforms.rect_x + half_size.x, uniforms.rect_y + half_size.y);
    let dist = sdf_rounded_rect(px, center, half_size, uniforms.radius);
    let cov = clamp(0.5 - dist, 0.0, 1.0);
    if (cov <= 0.0) {
        return;
    }

    let sigma = clamp(uniforms.std_dev, 0.5, 32.0);
    let step = max(1, i32(ceil(sigma * 0.5)));
    let inv_two_sigma2 = 0.5 / (sigma * sigma);
    let max_x = i32(uniforms.tile_width) - 1;
    let max_y = i32(uniforms.tile_height) - 1;

    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var weight_sum = 0.0;

    for (var dy = -3; dy <= 3; dy = dy + 1) {
        let oy = dy * step;
        let sy = clamp(i32(gid.y) + oy, 0, max_y);
        let row = u32(sy) * uniforms.tile_width;
        for (var dx = -3; dx <= 3; dx = dx + 1) {
            let ox = dx * step;
            let sx = clamp(i32(gid.x) + ox, 0, max_x);
            let d2 = f32(ox * ox + oy * oy);
            let w = exp(-d2 * inv_two_sigma2);
            acc = acc + unpack_bgra(src_pixels[row + u32(sx)]) * w;
            weight_sum = weight_sum + w;
        }
    }

    let idx = gid.y * uniforms.tile_width + gid.x;
    let orig = unpack_bgra(src_pixels[idx]);
    let blurred = acc / max(weight_sum, 1e-5);
    let out_color = mix(orig, blurred, cov);
    dst_pixels[idx] = pack_bgra(out_color);
}
