//! Minimal safe readers for NumPy `.npy` (`<f4`/`<f2`, C-order), stored `.npz` archives,
//! and raw ZeroTTS `voice.bin` embeddings.

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::Path;

use flate2::read::DeflateDecoder;
use native_worker_rpc::WorkerError;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";
const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_CDH_SIG: u32 = 0x0201_4b50;
const ZIP_LFH_SIG: u32 = 0x0403_4b50;

/// Load a little-endian float32 `.npy` array (version 1.0 or 2.0, C-order) into `(shape, data)`.
pub fn read_npy_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>), WorkerError> {
    let bytes = fs::read(path)?;
    parse_npy_f32(&bytes, path)
}

/// Parse a little-endian float32 `.npy` byte slice into `(shape, data)`.
pub fn parse_npy_f32(bytes: &[u8], label: &Path) -> Result<(Vec<usize>, Vec<f32>), WorkerError> {
    if bytes.len() < 10 || &bytes[..6] != NPY_MAGIC {
        return Err(WorkerError::Runtime(format!(
            "invalid npy magic in {}",
            label.display()
        )));
    }
    let major = bytes[6];
    let (header_len, data_offset) = match major {
        1 => {
            let len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
            (len, 10 + len)
        }
        2 => {
            if bytes.len() < 12 {
                return Err(WorkerError::Runtime(format!(
                    "truncated npy v2 header in {}",
                    label.display()
                )));
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12 + len)
        }
        other => {
            return Err(WorkerError::Runtime(format!(
                "unsupported npy version {other} in {}",
                label.display()
            )));
        }
    };

    if data_offset > bytes.len() {
        return Err(WorkerError::Runtime(format!(
            "truncated npy payload in {}",
            label.display()
        )));
    }
    let header_end = data_offset;
    let header_start = header_end - header_len;
    let header = std::str::from_utf8(&bytes[header_start..header_end])
        .map_err(|_| WorkerError::Runtime(format!("non-utf8 npy header in {}", label.display())))?;

    if !header.contains("'<f4'") && !header.contains("\"<f4\"") {
        return Err(WorkerError::Runtime(format!(
            "expected <f4 dtype in {}: {header}",
            label.display()
        )));
    }
    if header.contains("fortran_order': True") || header.contains("fortran_order\": True") {
        return Err(WorkerError::Runtime(format!(
            "fortran-order npy arrays are not supported in {}",
            label.display()
        )));
    }

    let shape = parse_shape_tuple(header).ok_or_else(|| {
        WorkerError::Runtime(format!("failed to parse npy shape in {}", label.display()))
    })?;
    let expected_elems: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| WorkerError::Runtime("npy shape overflows usize".into()))?;
    let expected_bytes = expected_elems
        .checked_mul(4)
        .ok_or_else(|| WorkerError::Runtime("npy byte size overflows usize".into()))?;

    let payload = &bytes[data_offset..];
    if payload.len() < expected_bytes {
        return Err(WorkerError::Runtime(format!(
            "npy payload too short in {}: got {} bytes, expected {expected_bytes}",
            label.display(),
            payload.len()
        )));
    }

    let mut data = Vec::with_capacity(expected_elems);
    for chunk in payload[..expected_bytes].chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok((shape, data))
}

/// Convert IEEE 754 binary16 (`<f2`) bits into `f32`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x03ff;

    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = u32::from(frac);
            let mut e = -14_i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 0x1f {
        let f32_frac = if frac == 0 { 0 } else { u32::from(frac) << 13 };
        sign | 0x7f80_0000 | f32_frac
    } else {
        let f32_exp = (u32::from(exp) + 112) << 23;
        sign | f32_exp | (u32::from(frac) << 13)
    };
    f32::from_bits(out_bits)
}

/// Parse a little-endian `<f4` or `<f2` `.npy` byte slice (including 0-d scalar `()`) into `(shape, data)`.
pub fn parse_npy_f32_or_f16(
    bytes: &[u8],
    label: &Path,
) -> Result<(Vec<usize>, Vec<f32>), WorkerError> {
    if bytes.len() < 10 || &bytes[..6] != NPY_MAGIC {
        return Err(WorkerError::Runtime(format!(
            "invalid npy magic in {}",
            label.display()
        )));
    }
    let major = bytes[6];
    let (header_len, data_offset) = match major {
        1 => {
            let len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
            (len, 10 + len)
        }
        2 => {
            if bytes.len() < 12 {
                return Err(WorkerError::Runtime(format!(
                    "truncated npy v2 header in {}",
                    label.display()
                )));
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12 + len)
        }
        other => {
            return Err(WorkerError::Runtime(format!(
                "unsupported npy version {other} in {}",
                label.display()
            )));
        }
    };

    if data_offset > bytes.len() {
        return Err(WorkerError::Runtime(format!(
            "truncated npy payload in {}",
            label.display()
        )));
    }
    let header_end = data_offset;
    let header_start = header_end - header_len;
    let header = std::str::from_utf8(&bytes[header_start..header_end])
        .map_err(|_| WorkerError::Runtime(format!("non-utf8 npy header in {}", label.display())))?;

    let is_f32 = header.contains("'<f4'") || header.contains("\"<f4\"");
    let is_f16 = header.contains("'<f2'") || header.contains("\"<f2\"");
    if !is_f32 && !is_f16 {
        return Err(WorkerError::Runtime(format!(
            "expected <f4 or <f2 dtype in {}: {header}",
            label.display()
        )));
    }
    if header.contains("fortran_order': True") || header.contains("fortran_order\": True") {
        return Err(WorkerError::Runtime(format!(
            "fortran-order npy arrays are not supported in {}",
            label.display()
        )));
    }

    let shape = parse_shape_tuple(header).ok_or_else(|| {
        WorkerError::Runtime(format!("failed to parse npy shape in {}", label.display()))
    })?;
    let expected_elems: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| WorkerError::Runtime("npy shape overflows usize".into()))?;
    let elem_size = if is_f32 { 4usize } else { 2usize };
    let expected_bytes = expected_elems
        .checked_mul(elem_size)
        .ok_or_else(|| WorkerError::Runtime("npy byte size overflows usize".into()))?;

    let payload = &bytes[data_offset..];
    if payload.len() < expected_bytes {
        return Err(WorkerError::Runtime(format!(
            "npy payload too short in {}: got {} bytes, expected {expected_bytes}",
            label.display(),
            payload.len()
        )));
    }

    let mut data = Vec::with_capacity(expected_elems);
    if is_f32 {
        for chunk in payload[..expected_bytes].chunks_exact(4) {
            data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
    } else {
        for chunk in payload[..expected_bytes].chunks_exact(2) {
            data.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
        }
    }
    Ok((shape, data))
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, WorkerError> {
    let end = off.checked_add(2).ok_or_else(|| WorkerError::Runtime("zip offset overflow".into()))?;
    let s = bytes
        .get(off..end)
        .ok_or_else(|| WorkerError::Runtime("truncated zip archive".into()))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, WorkerError> {
    let end = off.checked_add(4).ok_or_else(|| WorkerError::Runtime("zip offset overflow".into()))?;
    let s = bytes
        .get(off..end)
        .ok_or_else(|| WorkerError::Runtime("truncated zip archive".into()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Read all uncompressed (`STORED`, method 0) entries from a `.npz` ZIP archive.
pub fn read_npz_stored(path: &Path) -> Result<HashMap<String, Vec<u8>>, WorkerError> {
    read_npz_inner(path, false)
}

/// Read both `STORED` (method 0) and `DEFLATE` (method 8) entries from a `.npz` ZIP archive.
pub fn read_npz(path: &Path) -> Result<HashMap<String, Vec<u8>>, WorkerError> {
    read_npz_inner(path, true)
}

fn read_npz_inner(path: &Path, allow_deflate: bool) -> Result<HashMap<String, Vec<u8>>, WorkerError> {
    let bytes = fs::read(path).map_err(|e| {
        WorkerError::Runtime(format!("failed to read npz {}: {e}", path.display()))
    })?;
    if bytes.len() < 22 {
        return Err(WorkerError::Runtime(format!(
            "invalid npz archive (too small): {}",
            path.display()
        )));
    }
    let search_start = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for i in (search_start..=bytes.len() - 22).rev() {
        if read_u32_le(&bytes, i)? == ZIP_EOCD_SIG {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| {
        WorkerError::Runtime(format!("missing zip EOCD in {}", path.display()))
    })?;
    let entry_count = usize::from(read_u16_le(&bytes, eocd + 10)?);
    let cd_offset = read_u32_le(&bytes, eocd + 16)? as usize;

    let mut entries = HashMap::with_capacity(entry_count);
    let mut cursor = cd_offset;
    for _ in 0..entry_count {
        if read_u32_le(&bytes, cursor)? != ZIP_CDH_SIG {
            return Err(WorkerError::Runtime(format!(
                "invalid zip central directory header in {}",
                path.display()
            )));
        }
        let method = read_u16_le(&bytes, cursor + 10)?;
        let comp_size = read_u32_le(&bytes, cursor + 20)? as usize;
        let uncomp_size = read_u32_le(&bytes, cursor + 24)? as usize;
        let name_len = usize::from(read_u16_le(&bytes, cursor + 28)?);
        let extra_len = usize::from(read_u16_le(&bytes, cursor + 30)?);
        let comment_len = usize::from(read_u16_le(&bytes, cursor + 32)?);
        let lfh_offset = read_u32_le(&bytes, cursor + 42)? as usize;

        let name_start = cursor + 46;
        let name_end = name_start + name_len;
        let name = std::str::from_utf8(bytes.get(name_start..name_end).ok_or_else(|| {
            WorkerError::Runtime(format!("truncated zip filename in {}", path.display()))
        })?)
        .map_err(|_| WorkerError::Runtime(format!("non-utf8 zip filename in {}", path.display())))?
        .to_string();
        cursor = name_end + extra_len + comment_len;

        if read_u32_le(&bytes, lfh_offset)? != ZIP_LFH_SIG {
            return Err(WorkerError::Runtime(format!(
                "invalid zip local file header for '{name}' in {}",
                path.display()
            )));
        }
        let lfh_name_len = usize::from(read_u16_le(&bytes, lfh_offset + 26)?);
        let lfh_extra_len = usize::from(read_u16_le(&bytes, lfh_offset + 28)?);
        let data_start = lfh_offset + 30 + lfh_name_len + lfh_extra_len;

        let payload = match method {
            0 => {
                let data_end = data_start
                    .checked_add(uncomp_size.max(comp_size))
                    .ok_or_else(|| WorkerError::Runtime("zip entry overflows usize".into()))?;
                bytes
                    .get(data_start..data_end)
                    .ok_or_else(|| {
                        WorkerError::Runtime(format!(
                            "truncated zip entry '{name}' in {}",
                            path.display()
                        ))
                    })?
                    .to_vec()
            }
            8 if allow_deflate => {
                let data_end = data_start
                    .checked_add(comp_size)
                    .ok_or_else(|| WorkerError::Runtime("zip entry overflows usize".into()))?;
                let compressed = bytes.get(data_start..data_end).ok_or_else(|| {
                    WorkerError::Runtime(format!(
                        "truncated deflated zip entry '{name}' in {}",
                        path.display()
                    ))
                })?;
                let mut decoder = DeflateDecoder::new(compressed);
                let mut out = Vec::with_capacity(uncomp_size);
                decoder.read_to_end(&mut out).map_err(|e| {
                    WorkerError::Runtime(format!(
                        "failed to deflate npz entry '{name}' in {}: {e}",
                        path.display()
                    ))
                })?;
                out
            }
            other => {
                return Err(WorkerError::Runtime(format!(
                    "compressed npz entry '{name}' (method {other}) is not supported in {}",
                    path.display()
                )));
            }
        };
        entries.insert(name, payload);
    }
    Ok(entries)
}

/// Load a raw little-endian float32 ZeroTTS voice embedding (`voice.bin`) and validate size.
pub fn load_voice_bin(
    path: &Path,
    expected_queries: usize,
    d_model: usize,
) -> Result<Vec<f32>, WorkerError> {
    let expected_elems = expected_queries
        .checked_mul(d_model)
        .ok_or_else(|| WorkerError::Runtime("voice embedding dimensions overflow".into()))?;
    let expected_bytes = expected_elems
        .checked_mul(4)
        .ok_or_else(|| WorkerError::Runtime("voice embedding byte count overflows".into()))?;

    let bytes = fs::read(path)?;
    if bytes.len() != expected_bytes {
        return Err(WorkerError::Runtime(format!(
            "voice.bin size mismatch in {}: got {} bytes, expected {expected_bytes}",
            path.display(),
            bytes.len()
        )));
    }

    let mut data = Vec::with_capacity(expected_elems);
    for chunk in bytes.chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(data)
}

fn parse_shape_tuple(header: &str) -> Option<Vec<usize>> {
    let idx = header.find("shape")?;
    let rest = &header[idx..];
    let open = rest.find('(')?;
    let close = rest[open + 1..].find(')')?;
    let inner = &rest[open + 1..open + 1 + close];
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        dims.push(trimmed.parse::<usize>().ok()?);
    }
    Some(dims)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_v1_npy_f32() {
        let mut dict = b"{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2, 2), }".to_vec();
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(b' ');
        }
        dict.push(b'\n');

        let mut raw = Vec::new();
        raw.extend_from_slice(NPY_MAGIC);
        raw.extend_from_slice(&[1, 0]);
        raw.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        raw.extend_from_slice(&dict);
        for v in [1.0_f32, -2.5, 3.25, 0.0] {
            raw.extend_from_slice(&v.to_le_bytes());
        }

        let (shape, data) = parse_npy_f32(&raw, Path::new("test.npy")).unwrap();
        assert_eq!(shape, vec![1, 2, 2]);
        assert_eq!(data, vec![1.0, -2.5, 3.25, 0.0]);
    }

    #[test]
    fn rejects_wrong_dtype_npy() {
        let mut dict = b"{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }".to_vec();
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(b' ');
        }
        dict.push(b'\n');
        let mut raw = Vec::new();
        raw.extend_from_slice(NPY_MAGIC);
        raw.extend_from_slice(&[1, 0]);
        raw.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        raw.extend_from_slice(&dict);
        raw.extend_from_slice(&[0u8; 16]);
        assert!(parse_npy_f32(&raw, Path::new("bad.npy")).is_err());
    }

    #[test]
    fn parses_f16_and_scalar_npy() {
        let mut dict = b"{'descr': '<f2', 'fortran_order': False, 'shape': (2,), }".to_vec();
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(b' ');
        }
        dict.push(b'\n');
        let mut raw = Vec::new();
        raw.extend_from_slice(NPY_MAGIC);
        raw.extend_from_slice(&[1, 0]);
        raw.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        raw.extend_from_slice(&dict);
        raw.extend_from_slice(&0x3c00_u16.to_le_bytes()); // 1.0
        raw.extend_from_slice(&0xc000_u16.to_le_bytes()); // -2.0
        let (shape, data) = parse_npy_f32_or_f16(&raw, Path::new("f16.npy")).unwrap();
        assert_eq!(shape, vec![2]);
        assert_eq!(data, vec![1.0, -2.0]);

        let mut sdict = b"{'descr': '<f4', 'fortran_order': False, 'shape': (), }".to_vec();
        while (10 + sdict.len() + 1) % 64 != 0 {
            sdict.push(b' ');
        }
        sdict.push(b'\n');
        let mut sraw = Vec::new();
        sraw.extend_from_slice(NPY_MAGIC);
        sraw.extend_from_slice(&[1, 0]);
        sraw.extend_from_slice(&(sdict.len() as u16).to_le_bytes());
        sraw.extend_from_slice(&sdict);
        sraw.extend_from_slice(&1e-6_f32.to_le_bytes());
        let (sshape, sdata) = parse_npy_f32_or_f16(&sraw, Path::new("eps.npy")).unwrap();
        assert!(sshape.is_empty());
        assert!((sdata[0] - 1e-6).abs() < 1e-12);
    }

    #[test]
    fn reads_stored_npz_archive() {
        let name = b"a.npy";
        let payload = b"hello";
        let mut zip = Vec::new();
        let lfh_off = zip.len() as u32;
        zip.extend_from_slice(&ZIP_LFH_SIG.to_le_bytes());
        zip.extend_from_slice(&20_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes()); // stored
        zip.extend_from_slice(&0_u32.to_le_bytes());
        zip.extend_from_slice(&0_u32.to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(name);
        zip.extend_from_slice(payload);

        let cd_off = zip.len() as u32;
        zip.extend_from_slice(&ZIP_CDH_SIG.to_le_bytes());
        zip.extend_from_slice(&20_u16.to_le_bytes());
        zip.extend_from_slice(&20_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes()); // stored
        zip.extend_from_slice(&0_u32.to_le_bytes());
        zip.extend_from_slice(&0_u32.to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u32.to_le_bytes());
        zip.extend_from_slice(&lfh_off.to_le_bytes());
        zip.extend_from_slice(name);
        let cd_size = (zip.len() as u32) - cd_off;

        zip.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&1_u16.to_le_bytes());
        zip.extend_from_slice(&1_u16.to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());

        let tmp = std::env::temp_dir().join(format!("vs_npz_test_{}.npz", std::process::id()));
        fs::write(&tmp, &zip).unwrap();
        let entries = read_npz_stored(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(entries.get("a.npy").map(Vec::as_slice), Some(b"hello".as_slice()));
    }

    #[test]
    fn reads_deflate_compressed_npz_archive() {
        use flate2::Compression;
        use flate2::write::DeflateEncoder;
        use std::io::Write;

        let name = b"expr.npy";
        let payload = b"kitten-tts-deflate-payload-1234567890-1234567890";
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(payload).unwrap();
        let compressed = encoder.finish().unwrap();

        let mut zip = Vec::new();
        let lfh_off = zip.len() as u32;
        zip.extend_from_slice(&ZIP_LFH_SIG.to_le_bytes());
        zip.extend_from_slice(&20_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&8_u16.to_le_bytes()); // deflate
        zip.extend_from_slice(&0_u32.to_le_bytes());
        zip.extend_from_slice(&0_u32.to_le_bytes());
        zip.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(name);
        zip.extend_from_slice(&compressed);

        let cd_off = zip.len() as u32;
        zip.extend_from_slice(&ZIP_CDH_SIG.to_le_bytes());
        zip.extend_from_slice(&20_u16.to_le_bytes());
        zip.extend_from_slice(&20_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&8_u16.to_le_bytes()); // deflate
        zip.extend_from_slice(&0_u32.to_le_bytes());
        zip.extend_from_slice(&0_u32.to_le_bytes());
        zip.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u32.to_le_bytes());
        zip.extend_from_slice(&lfh_off.to_le_bytes());
        zip.extend_from_slice(name);
        let cd_size = (zip.len() as u32) - cd_off;

        zip.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());
        zip.extend_from_slice(&1_u16.to_le_bytes());
        zip.extend_from_slice(&1_u16.to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0_u16.to_le_bytes());

        let tmp = std::env::temp_dir().join(format!("vs_npz_deflate_{}.npz", std::process::id()));
        fs::write(&tmp, &zip).unwrap();
        let entries = read_npz(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(entries.get("expr.npy").map(Vec::as_slice), Some(payload.as_slice()));
    }
}
