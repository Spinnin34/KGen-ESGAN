// ONNX IR 8 subset for exporting SR networks with opset 17.
use super::*;
use prost::Message;
use std::{fs::File, io::Write};
#[derive(Message, Clone)]
struct Model {
    #[prost(int64, tag = "1")]
    ir: i64,
    #[prost(string, tag = "2")]
    producer: String,
    #[prost(message, required, tag = "7")]
    graph: Graph,
    #[prost(message, repeated, tag = "8")]
    ops: Vec<Opset>,
}
#[derive(Message, Clone)]
struct Opset {
    #[prost(int64, tag = "2")]
    version: i64,
}
#[derive(Message, Clone)]
struct Graph {
    #[prost(message, repeated, tag = "1")]
    nodes: Vec<Node>,
    #[prost(string, tag = "2")]
    name: String,
    #[prost(message, repeated, tag = "5")]
    weights: Vec<Weight>,
    #[prost(message, repeated, tag = "11")]
    inputs: Vec<TensorInfo>,
    #[prost(message, repeated, tag = "12")]
    outputs: Vec<TensorInfo>,
}
#[derive(Message, Clone)]
struct Weight {
    #[prost(int64, repeated, tag = "1")]
    shape: Vec<i64>,
    #[prost(int32, tag = "2")]
    kind_id: i32,
    #[prost(string, tag = "8")]
    name: String,
    #[prost(bytes = "vec", tag = "9")]
    dataset: Vec<u8>,
}
#[derive(Message, Clone)]
struct Node {
    #[prost(string, repeated, tag = "1")]
    inputs: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    outputs: Vec<String>,
    #[prost(string, tag = "4")]
    op: String,
    #[prost(message, repeated, tag = "5")]
    attributes: Vec<Attribute>,
}
#[derive(Message, Clone)]
struct Attribute {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(float, optional, tag = "2")]
    f: Option<f32>,
    #[prost(int64, optional, tag = "3")]
    i: Option<i64>,
    #[prost(bytes = "vec", optional, tag = "4")]
    s: Option<Vec<u8>>,
    #[prost(int64, repeated, tag = "8")]
    ints: Vec<i64>,
    #[prost(int32, tag = "20")]
    kind_id: i32,
}
#[derive(Message, Clone)]
struct TensorInfo {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, required, tag = "2")]
    kind_id: TypeInfo,
}
#[derive(Message, Clone)]
struct TypeInfo {
    #[prost(message, required, tag = "1")]
    tensor: TensorType,
}
#[derive(Message, Clone)]
struct TensorType {
    #[prost(int32, tag = "1")]
    elem: i32,
    #[prost(message, required, tag = "2")]
    shape: Shape,
}
#[derive(Message, Clone)]
struct Shape {
    #[prost(message, repeated, tag = "1")]
    dims: Vec<Dim>,
}
#[derive(Message, Clone)]
struct Dim {
    #[prost(int64, optional, tag = "1")]
    value: Option<i64>,
    #[prost(string, optional, tag = "2")]
    name: Option<String>,
}
fn value(name: &str, h: &str, w: &str) -> TensorInfo {
    let fixed = |n| Dim {
        value: Some(n),
        name: None,
    };
    let variable = |s: &str| Dim {
        value: None,
        name: Some(s.into()),
    };
    TensorInfo {
        name: name.into(),
        kind_id: TypeInfo {
            tensor: TensorType {
                elem: 1,
                shape: Shape {
                    dims: vec![fixed(1), fixed(3), variable(h), variable(w)],
                },
            },
        },
    }
}
fn integer(name: &str, i: i64) -> Attribute {
    Attribute {
        name: name.into(),
        i: Some(i),
        kind_id: 2,
        ..Default::default()
    }
}
fn text(name: &str, v: &str) -> Attribute {
    Attribute {
        name: name.into(),
        s: Some(v.as_bytes().to_vec()),
        kind_id: 3,
        ..Default::default()
    }
}
impl Graph {
    fn op(&mut self, op: &str, inputs: &[&str], attributes: Vec<Attribute>) -> String {
        let name = format!("v{}", self.nodes.len());
        self.nodes.push(Node {
            op: op.into(),
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: vec![name.clone()],
            attributes,
        });
        name
    }
    fn conv(&mut self, x: &str, p: &str) -> String {
        self.op(
            "Conv",
            &[x, &format!("{p}.weight"), &format!("{p}.bias")],
            vec![Attribute {
                name: "pads".into(),
                kind_id: 7,
                ints: vec![1, 1, 1, 1],
                ..Default::default()
            }],
        )
    }
    fn act(&mut self, x: &str) -> String {
        self.op(
            "LeakyRelu",
            &[x],
            vec![Attribute {
                name: "alpha".into(),
                kind_id: 1,
                f: Some(0.2),
                ..Default::default()
            }],
        )
    }
    fn residual(&mut self, x: &str, y: &str) -> String {
        let z = self.op("Mul", &[y, "factor"], vec![]);
        self.op("Add", &[x, &z], vec![])
    }
    fn dense(&mut self, x: &str, p: &str) -> String {
        let mut v = vec![x.to_owned()];
        for i in 1..=5 {
            let input = if i == 1 {
                x.to_owned()
            } else {
                self.op(
                    "Concat",
                    &v.iter().map(String::as_str).collect::<Vec<_>>(),
                    vec![integer("axis", 1)],
                )
            };
            let y = self.conv(&input, &format!("{p}.conv{i}"));
            if i == 5 {
                return self.residual(x, &y);
            }
            v.push(self.act(&y));
        }
        unreachable!()
    }
    fn tensor(&mut self, name: &str, t: &T) -> Result<()> {
        let mut dataset = vec![0; t.numel() * t.kind().elt_size_in_bytes()];
        t.contiguous().f_copy_data_u8(&mut dataset, t.numel())?;
        self.weights.push(Weight {
            shape: t.size(),
            kind_id: if t.kind() == Kind::Float { 1 } else { 7 },
            name: name.into(),
            dataset,
        });
        Ok(())
    }
}
pub fn rrdb(vs: &VarStore, k: i64, n: usize, destination: &Path, half: bool) -> Result<()> {
    let mut g = Graph {
        name: "RRDBNet".into(),
        inputs: vec![value("rgb", "h", "w")],
        ..Default::default()
    };
    let mut vars = vs.variables().into_iter().collect::<Vec<_>>();
    vars.sort_by(|x, y| x.0.cmp(&y.0));
    for (name, t) in vars {
        g.tensor(&name, &t)?;
    }
    g.tensor("factor", &T::from(0.2f32))?;
    g.tensor("scale", &T::from_slice(&[1f32, 1., 2., 2.]))?;
    let x = if k == 2 {
        let d = g.op("SpaceToDepth", &["rgb"], vec![integer("blocksize", 2)]);
        g.tensor(
            "indices",
            &T::from_slice(&[0i64, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11]),
        )?;
        g.op("Gather", &[&d, "indices"], vec![integer("axis", 1)])
    } else {
        "rgb".to_owned()
    };
    let base = g.conv(&x, "conv_first");
    let mut y = base.clone();
    for j in 0..n {
        let mut z = y.clone();
        for i in 1..=3 {
            z = g.dense(&z, &format!("body.{j}.rdb{i}"));
        }
        y = g.residual(&y, &z);
    }
    y = g.conv(&y, "conv_body");
    y = g.op("Add", &[&base, &y], vec![]);
    for i in 1..=2 {
        y = g.op(
            "Resize",
            &[&y, "", "scale"],
            vec![
                text("coordinate_transformation_mode", "asymmetric"),
                text("mode", "nearest"),
                text("nearest_mode", "floor"),
            ],
        );
        y = g.conv(&y, &format!("conv_up{i}"));
        y = g.act(&y);
    }
    y = g.conv(&y, "conv_hr");
    y = g.act(&y);
    y = g.conv(&y, "conv_last");
    save(g, &y, destination, half)
}
fn save(mut g: Graph, y: &str, destination: &Path, half: bool) -> Result<()> {
    if half {
        for t in &mut g.weights {
            if t.kind_id == 1 && t.name != "scale" {
                let tensor =
                    T::f_from_data_size(&t.dataset, &t.shape, Kind::Float)?.to_kind(Kind::Half);
                t.dataset.resize(tensor.numel() * 2, 0);
                tensor.f_copy_data_u8(&mut t.dataset, tensor.numel())?;
                t.kind_id = 10;
            }
        }
        for node in &mut g.nodes {
            for input in &mut node.inputs {
                if input == "rgb" {
                    *input = "rgb16".into();
                }
            }
        }
        g.nodes.insert(
            0,
            Node {
                op: "Cast".into(),
                inputs: vec!["rgb".into()],
                outputs: vec!["rgb16".into()],
                attributes: vec![integer("to", 10)],
            },
        );
        let output = g.op("Cast", &[y], vec![integer("to", 1)]);
        g.outputs.push(value(&output, "H", "W"));
    } else {
        g.outputs.push(value(y, "H", "W"));
    }
    let m = Model {
        ir: 8,
        producer: "KGen ESGAN".into(),
        graph: g,
        ops: vec![Opset { version: 17 }],
    };
    File::create_new(destination)?.write_all(&m.encode_to_vec())?;
    Ok(())
}

pub fn export(v: &VarStore, model: &str, destination: &Path, half: bool) -> Result<()> {
    match model {
        "RealESRGAN_x2plus" => rrdb(v, 2, 23, destination, half),
        "RealESRGAN_x4plus" | "RealESRNet_x4plus" => rrdb(v, 4, 23, destination, half),
        "RealESRGAN_x4plus_anime_6B" => rrdb(v, 4, 6, destination, half),
        "KGen-AnimeLite_x4" => srvgg(v, 4, destination, half),
        "realesr-animevideov3" | "KGen-Photo_x4" => srvgg(v, 16, destination, half),
        "realesr-general-x4v3" | "realesr-general-wdn-x4v3" => srvgg(v, 32, destination, half),
        _ => bail!("Arquitectura de exportación desconocida"),
    }
}
fn srvgg(vs: &VarStore, n: usize, destination: &Path, half: bool) -> Result<()> {
    let mut g = Graph {
        name: "SRVGGNetCompact".into(),
        inputs: vec![value("rgb", "h", "w")],
        ..Default::default()
    };
    let mut vars = vs.variables().into_iter().collect::<Vec<_>>();
    vars.sort_by(|x, y| x.0.cmp(&y.0));
    for (name, t) in vars {
        if t.dim() == 1 && name.ends_with(".weight") {
            g.tensor(&name, &t.view([-1, 1, 1]))?;
        } else {
            g.tensor(&name, &t)?;
        }
    }
    let mut y = "rgb".to_owned();
    for j in 0..=n {
        y = g.conv(&y, &format!("body.{}", 2 * j));
        y = g.op(
            "PRelu",
            &[&y, &format!("body.{}.weight", 2 * j + 1)],
            vec![],
        );
    }
    y = g.conv(&y, &format!("body.{}", 2 * n + 2));
    y = g.op(
        "DepthToSpace",
        &[&y],
        vec![integer("blocksize", 4), text("mode", "CRD")],
    );
    g.tensor("scale", &T::from_slice(&[1f32, 1., 4., 4.]))?;
    let base = g.op(
        "Resize",
        &["rgb", "", "scale"],
        vec![
            text("coordinate_transformation_mode", "asymmetric"),
            text("mode", "nearest"),
            text("nearest_mode", "floor"),
        ],
    );
    y = g.op("Add", &[&y, &base], vec![]);
    save(g, &y, destination, half)
}
