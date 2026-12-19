//! Minimal safe readers for NumPy `.npy` (`<f4`, C-order) and raw ZeroTTS `voice.bin` embeddings.

use std::fs;
use std::path::Path;

use native_worker_rpc::WorkerError;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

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
}
