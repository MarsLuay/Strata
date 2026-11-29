//! Resident vision worker: Rust owns the wire protocol and embedding output.
//! Native mtmd/GGML compute stays behind a synchronous, borrowed C ABI.
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::File;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

mod vision_placement;

type Sink = unsafe extern "C" fn(*mut c_void, *const f32, i32, i32, i32, i32) -> c_int;
type Encode = unsafe extern "C" fn(
    *mut c_void, *const c_char, Sink, *mut c_void, *mut c_char, usize,
) -> c_int;

const MAGIC: i32 = 0x31455653;

fn parse_enc(line: &[u8]) -> Option<(&[u8], &[u8])> {
    let rest = line.strip_prefix(b"ENC ")?;
    let split = rest.iter().rposition(|&c| c == b' ')?;
    let (image, output) = (&rest[..split], &rest[split + 1..]);
    if image.is_empty() || output.is_empty() || image.contains(&0) || output.contains(&0) {
        return None;
    }
    Some((image, output))
}

fn path_from_wire(bytes: &[u8]) -> io::Result<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Ok(PathBuf::from(std::ffi::OsStr::from_bytes(bytes)))
    }
    #[cfg(not(unix))]
    {
        let s = std::str::from_utf8(bytes)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "output path is not UTF-8"))?;
        Ok(PathBuf::from(s))
    }
}

fn embedding_size(tokens: i32, nx: i32, ny: i32, width: i32) -> Option<usize> {
    if tokens <= 0 || nx <= 0 || ny <= 0 || width <= 0 || nx.checked_mul(ny)? != tokens {
        return None;
    }
    let bytes = (tokens as usize).checked_mul(width as usize)?.checked_mul(4)?;
    (bytes <= isize::MAX as usize).then_some(bytes)
}

fn write_header(mut writer: impl Write, tokens: i32, nx: i32, ny: i32, width: i32) -> io::Result<()> {
    for value in [MAGIC, tokens, nx, ny, width] {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

struct Output {
    path: PathBuf,
    expected_width: i32,
    grid: Option<(i32, i32, i32)>,
    error: Option<String>,
}

// SAFETY: native code invokes this synchronously with a live Output and a
// contiguous float32 buffer owned by mtmd. The buffer never escapes this call.
unsafe extern "C" fn write_embeddings(
    user: *mut c_void, data: *const f32, tokens: i32, nx: i32, ny: i32, width: i32,
) -> c_int {
    if user.is_null() {
        return 1;
    }
    let output = unsafe { &mut *user.cast::<Output>() };
    let result = (|| -> io::Result<()> {
        let bytes = embedding_size(tokens, nx, ny, width)
            .filter(|_| width == output.expected_width)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid embedding dimensions"))?;
        if output.grid.is_some() || data.is_null() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid embedding buffer"));
        }
        let mut writer = BufWriter::new(File::create(&output.path)?);
        write_header(&mut writer, tokens, nx, ny, width)?;
        #[cfg(target_endian = "little")]
        {
            // Direct borrowed byte view; no intermediate embedding allocation.
            let slice = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes) };
            writer.write_all(slice)?;
        }
        #[cfg(target_endian = "big")]
        {
            let slice = unsafe { std::slice::from_raw_parts(data, bytes / 4) };
            for value in slice {
                writer.write_all(&value.to_le_bytes())?;
            }
        }
        writer.flush()?;
        output.grid = Some((tokens, nx, ny));
        Ok(())
    })();
    match result {
        Ok(()) => 0,
        Err(err) => {
            output.error = Some(format!("cannot write {}: {}", output.path.display(), err));
            1
        }
    }
}

fn safe_error(value: &str) -> String {
    value.replace(['\r', '\n'], " ")
}

fn serve(
    ctx: *mut c_void, width: i32, encode: Encode,
    mut input: impl BufRead, mut output: impl Write,
) -> io::Result<()> {
    writeln!(output, "READY {}", width)?;
    output.flush()?;
    let mut line = Vec::new();
    loop {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            return Ok(());
        }
        while matches!(line.last(), Some(b'\r' | b'\n')) {
            line.pop();
        }
        if line == b"QUIT" {
            return Ok(());
        }
        let Some((image, destination)) = parse_enc(&line) else {
            writeln!(output, "ERR expected: ENC <image> <output>")?;
            output.flush()?;
            continue;
        };
        let image = CString::new(image).expect("parse_enc rejects NUL");
        let path = match path_from_wire(destination) {
            Ok(path) => path,
            Err(e) => {
                writeln!(output, "ERR {}", safe_error(&e.to_string()))?;
                output.flush()?;
                continue;
            }
        };
        let mut state = Output { path, expected_width: width, grid: None, error: None };
        let mut error = [0u8; 2048];
        let start = Instant::now();
        let status = unsafe {
            encode(ctx, image.as_ptr(), write_embeddings, (&mut state as *mut Output).cast(),
                   error.as_mut_ptr().cast(), error.len())
        };
        match (status, state.grid) {
            (0, Some((tokens, nx, ny))) => {
                writeln!(output, "OK {} {} {} {:.0}", tokens, nx, ny, start.elapsed().as_secs_f64() * 1000.0)?;
            }
            _ => {
                let end = error.iter().position(|&x| x == 0).unwrap_or(error.len());
                let native = String::from_utf8_lossy(&error[..end]);
                let message = state.error.as_deref().unwrap_or(if native.is_empty() {
                    "vision encoder failed"
                } else {
                    native.as_ref()
                });
                writeln!(output, "ERR {}", safe_error(message))?;
            }
        }
        output.flush()?;
    }
}

/// Native entry point. Context and callback are valid for the whole call.
/// Native code retains ownership of the mtmd context and frees it on return.
#[no_mangle]
pub unsafe extern "C" fn strata_vision_run(ctx: *mut c_void, width: i32, encode: Option<Encode>) -> c_int {
    let Some(encode) = encode else { return 2; };
    if ctx.is_null() || width <= 0 {
        return 2;
    }
    match serve(ctx, width, encode, io::stdin().lock(), io::stdout().lock()) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("strata-vision: protocol I/O: {}", e);
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn protocol_paths_and_invalid_input() {
        assert_eq!(parse_enc(b"ENC a b.png out.bin"), Some((&b"a b.png"[..], &b"out.bin"[..])));
        for bad in [&b"ENC "[..], b"ENC a ", b"ENC a\0 x", b"OTHER a b"] {
            assert!(parse_enc(bad).is_none());
        }
    }
    unsafe extern "C" fn mock_encode(
        _ctx: *mut c_void, _image: *const c_char, sink: Sink, user: *mut c_void,
        _error: *mut c_char, _capacity: usize,
    ) -> c_int {
        let values = [1.0f32, -2.0, 3.0, 4.0];
        unsafe { sink(user, values.as_ptr(), 2, 2, 1, 2) }
    }

    #[test]
    fn resident_protocol_calls_native_sink_and_writes_sve1() {
        use std::time::{SystemTime, UNIX_EPOCH};
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let name = format!("strata-vision-test-{}-{}.bin", std::process::id(), stamp);
        let input = format!("INVALID\nENC image.png {}\nQUIT\n", name);
        let mut reply = Vec::new();
        serve(std::ptr::null_mut(), 2, mock_encode, input.as_bytes(), &mut reply).unwrap();
        let bytes = std::fs::read(&name).unwrap();
        std::fs::remove_file(&name).unwrap();
        let reply = String::from_utf8(reply).unwrap();
        assert!(reply.starts_with("READY 2\nERR expected: ENC <image> <output>\nOK 2 2 1 "));
        let mut expected = Vec::new();
        write_header(&mut expected, 2, 2, 1, 2).unwrap();
        for value in [1.0f32, -2.0, 3.0, 4.0] {
            expected.extend(value.to_le_bytes());
        }
        assert_eq!(bytes, expected);
    }

    #[test]
    fn binary_header_and_dimensions() {
        let mut header = Vec::new();
        write_header(&mut header, 6, 2, 3, 4).unwrap();
        assert_eq!(&header[..4], b"SVE1");
        assert_eq!(header.len(), 20);
        assert_eq!(embedding_size(6, 2, 3, 4), Some(96));
        assert_eq!(embedding_size(6, 2, 4, 4), None);
        assert_eq!(embedding_size(0, 0, 0, 4), None);
    }
}
