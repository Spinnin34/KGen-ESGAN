use anyhow::{Context, Result, bail, ensure};
use prost::encoding::decode_varint;
use std::{collections::HashMap, ops::Range}; // Read tensor offsets without rebuilding the ONNX graph.
fn fields(mut b: &[u8], id: u64) -> Result<Vec<Range<usize>>> {
    let n = b.len();
    let mut r = vec![];
    while !b.is_empty() {
        let tag = decode_varint(&mut b)?;
        let len = match tag & 7 {
            0 => {
                decode_varint(&mut b)?;
                continue;
            }
            1 => 8,
            2 => decode_varint(&mut b)? as usize,
            5 => 4,
            _ => bail!("Campo protobuf no admitido"),
        };
        ensure!(len <= b.len(), "Modelo truncado");
        if tag >> 3 == id {
            r.push(n - b.len()..n - b.len() + len);
        }
        b = &b[len..];
    }
    Ok(r)
}
fn field(b: &[u8], id: u64) -> Result<Range<usize>> {
    fields(b, id)?
        .into_iter()
        .next()
        .context("Falta campo ONNX")
}
pub fn ranges(b: &[u8]) -> Result<HashMap<String, Range<usize>>> {
    let graph = field(b, 7)?;
    let mut map = HashMap::new();
    let mut idx = 1;
    for rg in fields(&b[graph.clone()], 5)? {
        let t = &b[graph.start + rg.start..graph.start + rg.end];
        let mut name = std::str::from_utf8(&t[field(t, 8)?])?.to_string();
        if name.starts_with("onnx::PRelu_") {
            name = format!("body.{idx}.weight");
            idx += 2;
        }
        let raw = field(t, 9)?;
        let pos = graph.start + rg.start;
        map.insert(name, pos + raw.start..pos + raw.end);
    }
    Ok(map)
}
