use super::*;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::Read;
use tiny_http::{Header, Method, Response, Server};

#[derive(Parser)]
#[command(
    name = "kgen serve",
    about = "Servicio local de predicciones · POST /predictions"
)]
struct Service {
    #[arg(long, default_value_t = 5000)]
    port: u16,
    #[arg(long)]
    cpu: bool,
    #[arg(long)]
    fast: bool,
    /// Terminar después de una petición
    #[arg(long)]
    once: bool,
}
#[derive(Deserialize)]
struct PredictionInput {
    img: String,
    version: Option<String>,
    scale: Option<f32>,
    tile: Option<u32>,
    face_enhance: Option<bool>,
}
#[derive(Deserialize)]
struct Payload {
    input: PredictionInput,
}
const MODELS: &[(&str, &str)] = &[
    ("General - RealESRGANplus", "RealESRGAN_x4plus"),
    ("KGen AnimeDetail", "KGen-AnimeDetail_x4"),
    ("KGen AnimeLite", "KGen-AnimeLite_x4"),
    ("KGen Photo Clean Edge", "KGen-PhotoCleanEdge_x4"),
    ("KGen Photo", "KGen-Photo_x4"),
    ("KGen Fusion", "KGen-Fusion_x4"),
    ("SPAN JPEG", "SPAN-JPEG_x4"),
    ("Paragon Nano", "Paragon-Nano_x2"),
    ("General - v3", "realesr-general-x4v3"),
    ("Anime - anime6B", "RealESRGAN_x4plus_anime_6B"),
    ("KGen Anime Clean Edge", "KGen-AnimeCleanEdge_x4"),
    ("AnimeVideo - v3", "realesr-animevideov3"),
    ("KGen Portrait", "KGen-Portrait_x4"),
    ("KGen AnimeRefined", "KGen-AnimeRefined_x4"),
    ("General - RealESRNet", "RealESRNet_x4plus"),
    ("General - suave", "realesr-general-wdn-x4v3"),
];
fn resolve(name: &str) -> Result<&'static str> {
    MODELS
        .iter()
        .find(|(alias, id)| name == *alias || name == *id)
        .map(|pair| pair.1)
        .context("Versión desconocida")
}
pub(super) fn catalog() -> Value {
    let models:Vec<_>=MODELS.iter().map(|(alias,id)|json!({"id":id,"version":alias,"native_scale":if id.contains("x2"){2}else{4},"face_enhance":!id.to_ascii_lowercase().contains("anime")})).collect();
    json!({"schema":1,"models":models,"scale":{"min":0.1,"max":8,"presets":[2,3,4,6,8]},"max_input_pixels":8000000,"max_output_pixels":64000000})
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    model: String,
    scale: f32,
    tile: Option<u32>,
    fast: Option<bool>,
    face_enhance: Option<bool>,
}
pub(super) fn configure(a: &mut Args, path: &Path) -> Result<()> {
    let profile: Profile =
        serde_json::from_slice(&fs::read(path)?).context("Perfil JSON incorrecto")?;
    if a.model == "auto" {
        a.model = resolve(&profile.model)?.into();
    }
    a.scale.get_or_insert(profile.scale);
    a.tile_size = a.tile_size.or(profile.tile);
    a.fast |= profile.fast.unwrap_or(false) && !a.fp32 && !a.cpu;
    a.faces |=
        profile.face_enhance.unwrap_or(false) && !a.model.to_ascii_lowercase().contains("anime");
    Ok(())
}
fn predict(req: &mut tiny_http::Request, a: &Service, cache: &mut Option<Engine>) -> Result<Value> {
    let mut body = Vec::new();
    req.as_reader()
        .take(32 * 1024 * 1024 + 1)
        .read_to_end(&mut body)?;
    ensure!(body.len() <= 32 * 1024 * 1024, "Petición mayor de 32 MiB");
    let p = serde_json::from_slice::<Payload>(&body)?.input;
    let model = resolve(p.version.as_deref().unwrap_or("General - v3"))?;
    let scale = p.scale.unwrap_or(2.);
    let faces = p.face_enhance.unwrap_or(false) && !model.to_ascii_lowercase().contains("anime");
    let tile_size = p.tile.unwrap_or(256);
    ensure!(
        (0.1..=8.).contains(&scale) && (tile_size == 0 || (32..=65536).contains(&tile_size)),
        "Escala o bloque fuera de rango"
    );
    let (scheme, data) = p
        .img
        .split_once(',')
        .context("Usa una URL data:image en base64")?;
    ensure!(
        scheme.starts_with("data:image/") && scheme.ends_with(";base64"),
        "Solo se admiten imágenes incrustadas"
    );
    let bytes = STANDARD.decode(data)?;
    let reader = image::ImageReader::new(std::io::Cursor::new(&bytes)).with_guessed_format()?;
    reader.format().context("Imagen no reconocida")?;
    let (w, h) = reader.into_dimensions()?;
    ensure!(
        w as u64 * h as u64 <= 8_000_000
            && (w as f64 * h as f64) * (scale as f64).powi(2) <= 64_000_000.0,
        "Resolución excesiva para la API"
    );
    let src = image::load_from_memory(&bytes)?;
    drop(bytes);
    if cache
        .as_ref()
        .is_none_or(|m| m.args.model != model || m.args.faces != faces)
    {
        *cache = None;
        let mut args = Args::try_parse_from(["kgen", "-i", "input", "-o", "output", "-n", model])?;
        args.cpu = a.cpu;
        args.fast = a.fast || matches!(model, "KGen-PhotoCleanEdge_x4" | "KGen-AnimeCleanEdge_x4");
        args.faces = faces;
        *cache = Some(build_engine(args)?);
    }
    let engine = cache.as_mut().unwrap();
    engine.args.scale = Some(scale);
    engine.args.tile_size = Some(tile_size);
    let output = engine.enhance(&src, Path::new("result.png"))?;
    let mut buffer = std::io::Cursor::new(Vec::new());
    output.write_to(&mut buffer, image::ImageFormat::Png)?;
    Ok(
        json!({"status":"succeeded","model":model,"scale":scale,"width":output.width(),"height":output.height(),"native_scale":engine.k,"output":format!("data:image/png;base64,{}",STANDARD.encode(buffer.into_inner()))}),
    )
}
pub fn start() -> Result<()> {
    let a = cli::parse::<Service>(std::env::args_os().skip(1));
    let server = Server::http(("127.0.0.1", a.port)).map_err(|e| anyhow::anyhow!("{e}"))?;
    serve_requests(server, a)
}
fn serve_requests(server: Server, a: Service) -> Result<()> {
    let mut cache = None;
    eprintln!("Servicio local en http://127.0.0.1:{}", a.port);
    for mut req in server.incoming_requests() {
        let (status, json) = match (req.method(), req.url()) {
            (&Method::Get, "/models") => (200, catalog()),
            (&Method::Get, "/health-check") => (200, json!({"status":"READY"})),
            (&Method::Post, "/predictions") => match predict(&mut req, &a, &mut cache) {
                Ok(v) => (200, v),
                Err(e) => (422, json!({"status":"failed","error":e.to_string()})),
            },
            _ => (404, json!({"error":"Ruta no encontrada"})),
        };
        let _ = req.respond(
            Response::from_string(json.to_string())
                .with_status_code(status)
                .with_header(Header::from_bytes("Content-Type", "application/json").unwrap()),
        );
        if a.once {
            break;
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Write, net::TcpStream};
    #[test]
    fn http_prediction() -> Result<()> {
        let server = Server::http(("127.0.0.1", 0)).map_err(|e| anyhow::anyhow!("{e}"))?;
        let addr = server.server_addr().to_ip().unwrap();
        let worker = std::thread::spawn(move || {
            serve_requests(
                server,
                Service {
                    port: addr.port(),
                    cpu: true,
                    fast: false,
                    once: true,
                },
            )
        });
        let img = STANDARD.encode(include_bytes!("../tests/sample.png"));
        let body=json!({"input":{"img":format!("data:image/png;base64,{img}"),"version":"General - v3","scale":2}}).to_string();
        let mut con = TcpStream::connect(addr)?;
        con.set_read_timeout(Some(std::time::Duration::from_secs(30)))?;
        write!(
            con,
            "POST /predictions HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        )?;
        let mut resp = String::new();
        con.read_to_string(&mut resp)?;
        worker.join().unwrap()?;
        let json: Value = serde_json::from_str(resp.split_once("\r\n\r\n").unwrap().1)?;
        assert_eq!(json["status"], "succeeded");
        let bytes = STANDARD.decode(json["output"].as_str().unwrap().split_once(',').unwrap().1)?;
        let result = image::load_from_memory(&bytes)?;
        assert_eq!((result.width(), result.height()), (256, 192));
        Ok(())
    }
}
