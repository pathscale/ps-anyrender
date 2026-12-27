//! Apple Metal (`wgpu`) implementation of [`TileExecutor`] running `TILE_RASTER_WGSL`
//! and `TILE_PRESENT_WGSL` for side-by-side benchmarking against direct Apple9 GPU (`envyrs`).

use crate::{
    BlurUniforms, PresentUniforms, TILE_BACKDROP_BLUR_WGSL, TILE_PRESENT_WGSL, TILE_RASTER_WGSL,
    TILE_SIZE, TileCoord, TileExecutor, TilePrimitive, TileUniforms, prim_kind,
};
use rustc_hash::FxHashMap;
use wgpu::util::DeviceExt;

fn struct_as_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) }
}

fn slice_as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    unsafe {
        core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len() * size_of::<T>())
    }
}

/// GPU executor backed by `wgpu` (Metal on macOS).
pub struct WgpuTileExecutor {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    raster_pipeline: wgpu::ComputePipeline,
    raster_bgl: wgpu::BindGroupLayout,
    present_pipeline: wgpu::ComputePipeline,
    present_bgl: wgpu::BindGroupLayout,
    blur_pipeline: wgpu::ComputePipeline,
    blur_bgl: wgpu::BindGroupLayout,
    tile_scratch: wgpu::Buffer,
    tiles: FxHashMap<TileCoord, wgpu::Buffer>,
    surface_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    surface_width: u32,
    surface_height: u32,
    surface_stride_px: u32,
}

/// Align pixel stride up to 64 pixels (256 bytes), matching `wgpu::COPY_BYTES_PER_ROW_ALIGNMENT`.
pub const fn aligned_stride_px(width: u32) -> u32 {
    let min_w = if width == 0 { 1 } else { width };
    (min_w + 63) & !63
}

impl WgpuTileExecutor {
    /// Initialize a standalone headless `wgpu` compute executor (Metal on macOS).
    pub fn new(surface_width: u32, surface_height: u32) -> Result<Self, String> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL | wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .map_err(|e| format!("request_adapter failed: {e}"))?;

        let adapter_name = format!(
            "{} ({:?})",
            adapter.get_info().name,
            adapter.get_info().backend
        );

        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .map_err(|e| format!("request_device failed: {e}"))?;

        Ok(Self::from_device(
            device,
            queue,
            adapter_name,
            surface_width,
            surface_height,
        ))
    }

    /// Initialize an executor on an existing `wgpu::Device` and `wgpu::Queue` (used by `TileWindowRenderer`).
    pub fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        surface_width: u32,
        surface_height: u32,
    ) -> Self {

        let raster_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tile_raster"),
            source: wgpu::ShaderSource::Wgsl(TILE_RASTER_WGSL.into()),
        });
        let present_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tile_present"),
            source: wgpu::ShaderSource::Wgsl(TILE_PRESENT_WGSL.into()),
        });

        let raster_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile_raster_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let raster_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tile_raster_layout"),
            bind_group_layouts: &[Some(&raster_bgl)],
            immediate_size: 0,
        });
        let raster_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tile_raster_pipeline"),
            layout: Some(&raster_layout),
            module: &raster_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let present_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile_present_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let present_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tile_present_layout"),
            bind_group_layouts: &[Some(&present_bgl)],
            immediate_size: 0,
        });
        let present_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tile_present_pipeline"),
            layout: Some(&present_layout),
            module: &present_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let blur_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tile_backdrop_blur"),
            source: wgpu::ShaderSource::Wgsl(TILE_BACKDROP_BLUR_WGSL.into()),
        });
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile_blur_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let blur_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tile_blur_layout"),
            bind_group_layouts: &[Some(&blur_bgl)],
            immediate_size: 0,
        });
        let blur_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("tile_blur_pipeline"),
            layout: Some(&blur_layout),
            module: &blur_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let tile_scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_512_blur_scratch"),
            size: u64::from(TILE_SIZE) * u64::from(TILE_SIZE) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let surface_stride_px = aligned_stride_px(surface_width);
        let surface_bytes = u64::from(surface_stride_px) * u64::from(surface_height.max(1)) * 4;
        let surface_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_surface_bgra8"),
            size: surface_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_surface_readback"),
            size: surface_bytes.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            device,
            queue,
            adapter_name,
            raster_pipeline,
            raster_bgl,
            present_pipeline,
            present_bgl,
            blur_pipeline,
            blur_bgl,
            tile_scratch,
            tiles: FxHashMap::default(),
            surface_buf,
            staging_buf,
            surface_width,
            surface_height,
            surface_stride_px,
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn surface_buffer(&self) -> &wgpu::Buffer {
        &self.surface_buf
    }

    pub fn surface_stride_px(&self) -> u32 {
        self.surface_stride_px
    }

    pub fn resize_surface(&mut self, surface_width: u32, surface_height: u32) {
        let surface_stride_px = aligned_stride_px(surface_width);
        let surface_bytes = u64::from(surface_stride_px) * u64::from(surface_height.max(1)) * 4;
        self.surface_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_surface_bgra8"),
            size: surface_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tile_surface_readback"),
            size: surface_bytes.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.surface_width = surface_width;
        self.surface_height = surface_height;
        self.surface_stride_px = surface_stride_px;
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn cached_tile_buffers(&self) -> usize {
        self.tiles.len()
    }

    /// Block until all submitted GPU work has finished.
    pub fn wait_idle(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Read back the current BGRA8 output surface from the GPU (tightly packed `width * height * 4`).
    pub fn readback_surface(&self) -> Result<Vec<u8>, String> {
        let row_bytes = (self.surface_width as usize) * 4;
        let stride_bytes = (self.surface_stride_px as usize) * 4;
        let total_bytes = (stride_bytes * self.surface_height as usize) as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tile_readback"),
            });
        encoder.copy_buffer_to_buffer(&self.surface_buf, 0, &self.staging_buf, 0, total_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.staging_buf.slice(0..total_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| format!("map_async recv failed: {e}"))?
            .map_err(|e| format!("map_async failed: {e:?}"))?;

        let mapped = slice.get_mapped_range();
        let data = if stride_bytes == row_bytes {
            mapped.to_vec()
        } else {
            let mut out = Vec::with_capacity(row_bytes * self.surface_height as usize);
            for y in 0..self.surface_height as usize {
                let start = y * stride_bytes;
                out.extend_from_slice(&mapped[start..start + row_bytes]);
            }
            out
        };
        drop(mapped);
        self.staging_buf.unmap();
        Ok(data)
    }
}

impl TileExecutor for WgpuTileExecutor {
    type Error = String;

    fn raster_tile(
        &mut self,
        coord: TileCoord,
        uniforms: &TileUniforms,
        primitives: &[TilePrimitive],
        atlas_data: &[u32],
    ) -> Result<(), Self::Error> {
        let tile_bytes = u64::from(TILE_SIZE) * u64::from(TILE_SIZE) * 4;
        let tile_buf = self.tiles.entry(coord).or_insert_with(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tile_512_bgra8"),
                size: tile_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });

        let dummy = [TilePrimitive {
            kind: 0,
            color_rgba: 0,
            x: 0.0,
            y: 0.0,
            w: 0.0,
            h: 0.0,
            radius: 0.0,
            extra0: 0.0,
            atlas_offset: 0,
            atlas_w: 0,
            atlas_h: 0,
            _pad: 0,
        }];
        let prim_bytes = if primitives.is_empty() {
            slice_as_bytes(&dummy)
        } else {
            slice_as_bytes(primitives)
        };
        let prim_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tile_primitives"),
                contents: prim_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });

        let dummy_atlas = [0u32];
        let atlas_bytes = if atlas_data.is_empty() {
            slice_as_bytes(&dummy_atlas)
        } else {
            slice_as_bytes(atlas_data)
        };
        let atlas_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tile_atlas_data"),
                contents: atlas_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });

        let wg = TILE_SIZE.div_ceil(16);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tile_raster_enc"),
            });

        let mut cursor = 0usize;
        let mut preserve_dst = uniforms.preserve_dst;
        while cursor <= primitives.len() {
            let next_blur = primitives[cursor..]
                .iter()
                .position(|p| p.kind == prim_kind::BACKDROP_BLUR)
                .map(|rel| cursor + rel);
            let seg_end = next_blur.unwrap_or(primitives.len());
            let seg_count = (seg_end - cursor) as u32;

            if preserve_dst == 0 || seg_count > 0 {
                let seg_uniforms = TileUniforms {
                    prim_start: cursor as u32,
                    prim_count: seg_count,
                    preserve_dst,
                    ..*uniforms
                };
                let uniform_buf =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("tile_raster_uniforms"),
                            contents: struct_as_bytes(&seg_uniforms),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tile_raster_bg"),
                    layout: &self.raster_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: prim_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: tile_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: atlas_buf.as_entire_binding(),
                        },
                    ],
                });
                let mut pass =
                    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.raster_pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg, wg, 1);
            }
            preserve_dst = 1;

            let Some(blur_idx) = next_blur else {
                break;
            };
            let bp = primitives[blur_idx];
            encoder.copy_buffer_to_buffer(tile_buf, 0, &self.tile_scratch, 0, tile_bytes);
            let blur_uniforms = BlurUniforms {
                origin_x: uniforms.origin_x,
                origin_y: uniforms.origin_y,
                tile_width: uniforms.tile_width,
                tile_height: uniforms.tile_height,
                rect_x: bp.x,
                rect_y: bp.y,
                rect_w: bp.w,
                rect_h: bp.h,
                radius: bp.radius,
                std_dev: bp.extra0,
                _pad0: 0,
                _pad1: 0,
            };
            let blur_u_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tile_blur_uniforms"),
                    contents: struct_as_bytes(&blur_uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let blur_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tile_blur_bg"),
                layout: &self.blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: blur_u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.tile_scratch.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: tile_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass =
                    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.blur_pipeline);
                pass.set_bind_group(0, &blur_bg, &[]);
                pass.dispatch_workgroups(wg, wg, 1);
            }
            cursor = blur_idx + 1;
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    fn evict_tile(&mut self, coord: TileCoord) {
        self.tiles.remove(&coord);
    }

    fn present_tiles(&mut self, tiles: &[(TileCoord, PresentUniforms)]) -> Result<(), Self::Error> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tile_present_enc"),
            });
        let wg = TILE_SIZE.div_ceil(16);
        for (coord, uniforms) in tiles {
            let Some(tile_buf) = self.tiles.get(coord) else {
                continue;
            };
            let uniform_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("tile_present_uniforms"),
                    contents: struct_as_bytes(uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tile_present_bg"),
                layout: &self.present_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tile_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.surface_buf.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.present_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg, wg, 1);
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }
}
