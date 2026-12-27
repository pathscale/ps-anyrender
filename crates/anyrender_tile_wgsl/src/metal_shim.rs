//! Apple Metal instruction-capture shim: translates WGSL -> MSL via `naga` and compiles
//! through `Metal.framework` into an `MTLBinaryArchive` so we can inspect the exact
//! Apple9/G16 GPU binary emitted by Apple's compiler alongside `ps-codegen`.

use std::path::Path;

/// Result of translating WGSL to MSL and (on macOS) capturing Apple Metal's compiled binary archive.
#[derive(Clone, Debug)]
pub struct MetalCaptureReport {
    pub entry_point: String,
    pub msl_source: String,
    pub archive_bytes: usize,
    pub macho_offsets: Vec<usize>,
    pub mtlb_offsets: Vec<usize>,
}

/// Translate WGSL source to Metal Shading Language (MSL) using `naga`.
pub fn wgsl_to_msl(wgsl_source: &str) -> Result<String, String> {
    let module = naga::front::wgsl::parse_str(wgsl_source)
        .map_err(|e| format!("WGSL parse error: {}", e.emit_to_string(wgsl_source)))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| format!("WGSL validation error: {e}"))?;

    let mut options = naga::back::msl::Options::default();
    options.lang_version = (3, 1);
    let pipeline_options = naga::back::msl::PipelineOptions::default();
    let (msl, _translation_info) =
        naga::back::msl::write_string(&module, &info, &options, &pipeline_options)
            .map_err(|e| format!("MSL codegen error: {e}"))?;
    Ok(msl)
}

fn find_magic_offsets(data: &[u8], magic: &[u8; 4]) -> Vec<usize> {
    data.windows(4)
        .enumerate()
        .filter_map(|(i, w)| (w == magic).then_some(i))
        .collect()
}

/// Translate WGSL -> MSL, compile on Apple Metal, serialize an `MTLBinaryArchive` to `archive_path`,
/// and return the MSL + binary archive inspection report.
#[cfg(target_os = "macos")]
pub fn capture_metal_compute_binary(
    wgsl_source: &str,
    entry_point: &str,
    archive_path: &Path,
) -> Result<MetalCaptureReport, String> {
    let msl_source = wgsl_to_msl(wgsl_source)?;
    let archive_bytes = macos_compile_to_archive(&msl_source, entry_point, archive_path)?;
    let macho_offsets = find_magic_offsets(&archive_bytes, &[0xCF, 0xFA, 0xED, 0xFE]);
    let mtlb_offsets = find_magic_offsets(&archive_bytes, b"MTLB");
    Ok(MetalCaptureReport {
        entry_point: entry_point.to_string(),
        msl_source,
        archive_bytes: archive_bytes.len(),
        macho_offsets,
        mtlb_offsets,
    })
}

#[cfg(not(target_os = "macos"))]
pub fn capture_metal_compute_binary(
    wgsl_source: &str,
    entry_point: &str,
    _archive_path: &Path,
) -> Result<MetalCaptureReport, String> {
    let msl_source = wgsl_to_msl(wgsl_source)?;
    Ok(MetalCaptureReport {
        entry_point: entry_point.to_string(),
        msl_source,
        archive_bytes: 0,
        macho_offsets: Vec::new(),
        mtlb_offsets: Vec::new(),
    })
}

#[cfg(target_os = "macos")]
fn macos_compile_to_archive(
    msl_source: &str,
    entry_point: &str,
    archive_path: &Path,
) -> Result<Vec<u8>, String> {
    use core::ffi::{CStr, c_char, c_void};
    use std::ffi::CString;

    type Id = *mut c_void;
    type Sel = *const c_void;

    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> Id;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend();
    }

    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }

    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}

    unsafe fn sel(name: &[u8]) -> Sel {
        unsafe { sel_registerName(name.as_ptr().cast()) }
    }

    unsafe fn cls(name: &[u8]) -> Id {
        unsafe { objc_getClass(name.as_ptr().cast()) }
    }

    unsafe fn msg0(obj: Id, s: Sel) -> Id {
        let f: unsafe extern "C" fn(Id, Sel) -> Id =
            unsafe { core::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    unsafe fn msg1(obj: Id, s: Sel, a: Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id) -> Id =
            unsafe { core::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a) }
    }

    unsafe fn msg2_bool(obj: Id, s: Sel, a: Id, b: *mut Id) -> bool {
        let f: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> i8 =
            unsafe { core::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a, b) != 0 }
    }

    unsafe fn msg2_id(obj: Id, s: Sel, a: Id, b: *mut Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
            unsafe { core::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a, b) }
    }

    unsafe fn msg3_id(obj: Id, s: Sel, a: Id, b: Id, c: *mut Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
            unsafe { core::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s, a, b, c) }
    }

    unsafe fn nsstring(s: &str) -> Result<Id, String> {
        let c = CString::new(s).map_err(|e| format!("CString error: {e}"))?;
        let ns_str_cls = unsafe { cls(b"NSString\0") };
        let f: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id =
            unsafe { core::mem::transmute(objc_msgSend as *const ()) };
        let out = unsafe { f(ns_str_cls, sel(b"stringWithUTF8String:\0"), c.as_ptr()) };
        if out.is_null() {
            Err("NSString creation failed".into())
        } else {
            Ok(out)
        }
    }

    unsafe fn nserror_desc(err: Id) -> String {
        if err.is_null() {
            return "unknown Metal error".into();
        }
        let desc = unsafe { msg0(err, sel(b"localizedDescription\0")) };
        if desc.is_null() {
            return "unknown Metal error".into();
        }
        let f: unsafe extern "C" fn(Id, Sel) -> *const c_char =
            unsafe { core::mem::transmute(objc_msgSend as *const ()) };
        let ptr = unsafe { f(desc, sel(b"UTF8String\0")) };
        if ptr.is_null() {
            "unknown Metal error".into()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    unsafe {
        let pool = msg0(msg0(cls(b"NSAutoreleasePool\0"), sel(b"alloc\0")), sel(b"init\0"));
        let result = (|| -> Result<Vec<u8>, String> {
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                return Err("MTLCreateSystemDefaultDevice returned null".into());
            }

            let src_ns = nsstring(msl_source)?;
            let mut err: Id = core::ptr::null_mut();
            let library = msg3_id(
                device,
                sel(b"newLibraryWithSource:options:error:\0"),
                src_ns,
                core::ptr::null_mut(),
                &mut err,
            );
            if library.is_null() {
                return Err(format!("Metal newLibraryWithSource failed: {}", nserror_desc(err)));
            }

            // Naga renames `main` to `main_` in MSL to avoid C++ main collision.
            let fn_names = [format!("{entry_point}_"), entry_point.to_string()];
            let mut func: Id = core::ptr::null_mut();
            for candidate in &fn_names {
                let name_ns = nsstring(candidate)?;
                func = msg1(library, sel(b"newFunctionWithName:\0"), name_ns);
                if !func.is_null() {
                    break;
                }
            }
            if func.is_null() {
                msg0(library, sel(b"release\0"));
                return Err(format!("Metal function '{entry_point}' not found in compiled library"));
            }

            let pipe_desc = msg0(
                msg0(cls(b"MTLComputePipelineDescriptor\0"), sel(b"alloc\0")),
                sel(b"init\0"),
            );
            msg1(pipe_desc, sel(b"setComputeFunction:\0"), func);

            let archive_desc = msg0(
                msg0(cls(b"MTLBinaryArchiveDescriptor\0"), sel(b"alloc\0")),
                sel(b"init\0"),
            );
            let mut err: Id = core::ptr::null_mut();
            let archive = msg2_id(
                device,
                sel(b"newBinaryArchiveWithDescriptor:error:\0"),
                archive_desc,
                &mut err,
            );
            if archive.is_null() {
                msg0(archive_desc, sel(b"release\0"));
                msg0(pipe_desc, sel(b"release\0"));
                msg0(func, sel(b"release\0"));
                msg0(library, sel(b"release\0"));
                return Err(format!(
                    "newBinaryArchiveWithDescriptor failed: {}",
                    nserror_desc(err)
                ));
            }

            let mut err: Id = core::ptr::null_mut();
            let added = msg2_bool(
                archive,
                sel(b"addComputePipelineFunctionsWithDescriptor:error:\0"),
                pipe_desc,
                &mut err,
            );
            if !added {
                msg0(archive, sel(b"release\0"));
                msg0(archive_desc, sel(b"release\0"));
                msg0(pipe_desc, sel(b"release\0"));
                msg0(func, sel(b"release\0"));
                msg0(library, sel(b"release\0"));
                return Err(format!(
                    "addComputePipelineFunctionsWithDescriptor failed: {}",
                    nserror_desc(err)
                ));
            }

            let path_str = archive_path
                .to_str()
                .ok_or_else(|| "archive_path is not valid UTF-8".to_string())?;
            let path_ns = nsstring(path_str)?;
            let url = msg1(cls(b"NSURL\0"), sel(b"fileURLWithPath:\0"), path_ns);
            let mut err: Id = core::ptr::null_mut();
            let ok = msg2_bool(archive, sel(b"serializeToURL:error:\0"), url, &mut err);

            msg0(archive, sel(b"release\0"));
            msg0(archive_desc, sel(b"release\0"));
            msg0(pipe_desc, sel(b"release\0"));
            msg0(func, sel(b"release\0"));
            msg0(library, sel(b"release\0"));

            if !ok {
                return Err(format!("MTLBinaryArchive serializeToURL failed: {}", nserror_desc(err)));
            }

            std::fs::read(archive_path)
                .map_err(|e| format!("failed to read serialized archive: {e}"))
        })();
        msg0(pool, sel(b"drain\0"));
        result
    }
}
