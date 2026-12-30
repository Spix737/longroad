//! Fully connected layers.

use super::Tensors;

/// y = w x + b.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Layer {
    /// `n_out` rows of `n_in` weights.
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub n_in: usize,
    pub n_out: usize,
}

impl Layer {
    /// `<name>.weight` and `<name>.bias` of a file.
    pub fn read(t: &Tensors, name: &str) -> Result<Layer, String> {
        let w = t.get(&format!("{name}.weight"))?;
        let &[n_out, n_in] = &w.shape[..] else { return Err(format!("{name}.weight is not a matrix")) };
        let b = t.expect(&format!("{name}.bias"), &[n_out])?;
        Ok(Layer { w: w.data.clone(), b: b.to_vec(), n_in, n_out })
    }

    /// The linear layers of a PyTorch `Sequential` that alternates them with activations:
    /// `<name>.0`, `<name>.2`, `<name>.4`, ... Checks that they fit together.
    pub fn read_all(t: &Tensors, name: &str) -> Result<Vec<Layer>, String> {
        let mut out: Vec<Layer> = Vec::new();
        while t.arrays.contains_key(&format!("{name}.{}.weight", 2 * out.len())) {
            let l = Layer::read(t, &format!("{name}.{}", 2 * out.len()))?;
            if out.last().is_some_and(|p| p.n_out != l.n_in) {
                return Err(format!("the layers of {name:?} do not fit together"));
            }
            out.push(l);
        }
        if out.is_empty() { Err(format!("the file has no layers {name:?}")) } else { Ok(out) }
    }
}
