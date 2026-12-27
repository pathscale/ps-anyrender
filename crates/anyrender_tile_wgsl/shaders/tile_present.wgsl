// Viewport compositor: blits visible 512x512 BGRA8 tiles into the output IOSurface
// using viewport scroll offsets, without re-rasterizing clean tiles.

struct PresentUniforms {
    surface_width: u32,
    surface_height: u32,
    surface_stride_px: u32,
    tile_size: u32,
    scroll_x: i32,
    scroll_y: i32,
    tile_origin_x: i32,
    tile_origin_y: i32,
}

@group(0) @binding(0) var<uniform> uniforms: PresentUniforms;
@group(0) @binding(1) var<storage, read> tile_pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> surface_pixels: array<u32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= uniforms.tile_size || gid.y >= uniforms.tile_size) {
        return;
    }

    let dst_x = uniforms.tile_origin_x + i32(gid.x) - uniforms.scroll_x;
    let dst_y = uniforms.tile_origin_y + i32(gid.y) - uniforms.scroll_y;

    if (dst_x < 0 || dst_y < 0) {
        return;
    }
    let ux = u32(dst_x);
    let uy = u32(dst_y);
    if (ux >= uniforms.surface_width || uy >= uniforms.surface_height) {
        return;
    }

    let src_idx = gid.y * uniforms.tile_size + gid.x;
    let dst_idx = uy * uniforms.surface_stride_px + ux;
    surface_pixels[dst_idx] = tile_pixels[src_idx];
}
