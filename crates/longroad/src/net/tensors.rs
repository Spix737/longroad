//! Weight files in the safetensors format, which Python reads and writes with the package of the
//! same name: the length of a JSON header, the header, and the raw numbers.

use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// Named arrays of `f32`, and notes about them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tensors {
    pub notes: BTreeMap<String, String>,
    pub arrays: BTreeMap<String, Array>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Array {
    pub shape: Vec<usize>,
    /// Row by row.
    pub data: Vec<f32>,
}

impl Tensors {
    pub fn from_bytes(bytes: &[u8]) -> Result<Tensors, String> {
        let len = bytes.get(..8).ok_or("the file is too short to be a safetensors file")?;
        let len = u64::from_le_bytes(len.try_into().unwrap()) as usize;
        let rest = &bytes[8..];
        let header = rest.get(..len).ok_or("not a safetensors file: its header is cut off")?;
        let header: Map<String, Value> =
            serde_json::from_slice(header).map_err(|e| format!("not a safetensors file: {e}"))?;
        let data = &rest[len..];
        let mut out = Tensors::default();
        for (name, v) in header {
            if name == "__metadata__" {
                for (k, x) in v.as_object().ok_or("bad metadata")? {
                    out.notes.insert(k.clone(), x.as_str().ok_or("metadata must be text")?.to_string());
                }
                continue;
            }
            let bad = |what: &str| format!("array {name:?}: {what}");
            if v["dtype"] != "F32" {
                return Err(bad(&format!("the type is {}, only F32 is supported", v["dtype"])));
            }
            let numbers = |v: &Value| -> Option<Vec<usize>> {
                v.as_array()?.iter().map(|x| x.as_u64().map(|x| x as usize)).collect()
            };
            let shape = numbers(&v["shape"]).ok_or_else(|| bad("bad shape"))?;
            let at = numbers(&v["data_offsets"]).filter(|x| x.len() == 2).ok_or_else(|| bad("bad offsets"))?;
            let raw = data.get(at[0]..at[1]).ok_or_else(|| bad("the file is cut off"))?;
            let count = shape.iter().try_fold(4usize, |a, &b| a.checked_mul(b)).ok_or_else(|| bad("bad shape"))?;
            if raw.len() != count {
                return Err(bad("the shape does not fit the data"));
            }
            let data: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            if data.iter().any(|x| !x.is_finite()) {
                return Err(bad("a number is not finite"));
            }
            out.arrays.insert(name, Array { shape, data });
        }
        Ok(out)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut header = Map::new();
        header.insert("__metadata__".into(), serde_json::json!(self.notes));
        let mut at = 0;
        for (name, a) in &self.arrays {
            let end = at + 4 * a.data.len();
            header
                .insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": a.shape, "data_offsets": [at, end]}));
            at = end;
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        // The numbers start at a multiple of 8.
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        for a in self.arrays.values() {
            out.extend(a.data.iter().flat_map(|x| x.to_le_bytes()));
        }
        out
    }

    /// Reads a file.
    pub fn load(path: &str) -> Result<Tensors, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Tensors::from_bytes(&bytes).map_err(|e| format!("{path}: {e}"))
    }

    pub fn insert(&mut self, name: &str, shape: &[usize], data: Vec<f32>) {
        assert_eq!(shape.iter().product::<usize>(), data.len(), "{name}");
        self.arrays.insert(name.into(), Array { shape: shape.to_vec(), data });
    }

    pub fn note(&self, name: &str) -> Result<&str, String> {
        self.notes.get(name).map(|x| x.as_str()).ok_or_else(|| format!("the file has no note {name:?}"))
    }

    pub fn number(&self, name: &str) -> Result<usize, String> {
        self.note(name)?.parse().map_err(|_| format!("the note {name:?} is not a number"))
    }

    pub fn get(&self, name: &str) -> Result<&Array, String> {
        self.arrays.get(name).ok_or_else(|| format!("the file has no array {name:?}"))
    }

    /// An array that must have this shape.
    pub fn expect(&self, name: &str, shape: &[usize]) -> Result<&[f32], String> {
        let a = self.get(name)?;
        if a.shape != shape {
            return Err(format!("array {name:?} has the shape {:?}, not {shape:?}", a.shape));
        }
        Ok(&a.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_round_trip() {
        let mut t = Tensors::default();
        t.notes.insert("kind".into(), "test".into());
        t.insert("b.weight", &[2, 3], vec![1.0, -2.5, 3.0, 0.0, 5.0, 6.25]);
        t.insert("a", &[], vec![7.0]);
        let bytes = t.to_bytes();
        assert_eq!(Tensors::from_bytes(&bytes).unwrap(), t);
        assert!(t.expect("b.weight", &[3, 2]).is_err());
        assert!(t.get("c").is_err());
        for cut in [0, 5, 20, bytes.len() - 1] {
            assert!(Tensors::from_bytes(&bytes[..cut]).is_err(), "{cut}");
        }
    }
}
