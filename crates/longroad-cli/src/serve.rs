//! The website, served from this computer, with this program as its engine.

use clap::Args;
use longroad::agents::{Library, spec};
use longroad::protocol::Session;
use std::collections::HashMap;
use std::io::Read;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tiny_http::{Header, Method, Request, Response, Server};

include!(concat!(env!("OUT_DIR"), "/site.rs"));

#[derive(Args)]
pub struct Serve {
    /// [default: 4321, or a free one if that is taken]
    #[arg(long)]
    port: Option<u16>,
    /// The address to listen on. 0.0.0.0 lets others in your network play too
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// An opponent of your own, as in --bot "Mine=bot:python my_bot.py"
    #[arg(long = "bot", value_name = "NAME=AGENT")]
    bots: Vec<String>,
    /// Do not open the browser
    #[arg(long)]
    quiet: bool,
}

const PORT: u16 = 4321;
/// Games of browser tabs that are kept at once. The one not used for longest goes first.
const SESSIONS: usize = 64;
const LARGEST_REQUEST: u64 = 1 << 20;

struct Tables {
    library: Arc<Library>,
    sessions: Mutex<HashMap<String, (Instant, Arc<Mutex<Session>>)>>,
    hello: String,
    /// Names under which this server may be called.
    hosts: Option<Vec<String>>,
}

pub fn serve(args: Serve, mut library: Library) -> Result<(), String> {
    let mut own = Vec::new();
    for bot in &args.bots {
        let (name, agent) =
            bot.split_once('=').ok_or_else(|| format!("--bot {bot:?} is not of the form NAME=AGENT"))?;
        // Which sizes of games it plays shows when it is made.
        let made: Vec<(u8, _)> = (2..=4).map(|n| (n, spec::agent(agent, n, &library))).collect();
        let players: Vec<u8> = made.iter().filter(|m| m.1.is_ok()).map(|m| m.0).collect();
        let Some((_, factory)) = made.iter().find(|m| m.1.is_ok()) else {
            return Err(made[0].1.as_ref().err().unwrap().clone());
        };
        let factory = factory.as_ref().unwrap().clone();
        library.add_agent(name, factory);
        own.push(serde_json::json!({ "name": name, "players": players }));
    }
    // Pages in the browser must not read files or start programs.
    library.seal();
    let listen = |port| Server::http((args.host.as_str(), port)).map_err(|e| (port, e));
    let server = match args.port {
        Some(port) => listen(port),
        None => listen(PORT).or_else(|_| listen(0)),
    };
    let server = server.map_err(|(port, e)| format!("cannot listen on {}:{port}: {e}", args.host))?;
    let port = server.server_addr().to_ip().map_or(PORT, |a| a.port());
    let local = matches!(args.host.as_str(), "127.0.0.1" | "localhost" | "::1");
    let tables = Tables {
        library: Arc::new(library),
        sessions: Mutex::default(),
        hello: serde_json::json!({
            "name": "longroad",
            "version": env!("CARGO_PKG_VERSION"),
            "site": env!("CARGO_PKG_HOMEPAGE"),
            "threads": longroad::arena::default_threads(),
            "bots": own
        })
        .to_string(),
        hosts: local.then(|| ["localhost", "127.0.0.1", "[::1]"].map(|h| format!("{h}:{port}")).to_vec()),
    };
    let url = format!("http://{}:{port}/", if args.host == "0.0.0.0" { "localhost" } else { &args.host });
    println!("Longroad is at {url}\nClose this window or press Ctrl+C to stop it.");
    if FILES.is_empty() {
        println!(
            "This build has no website in it: run `npm ci` and `npm run build` in the folder web, then build the program again."
        );
    } else if !args.quiet {
        open(&url);
    }
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                while let Ok(request) = server.recv() {
                    // Nobody waits for an answer that cannot be sent.
                    let _ = answer(request, &tables);
                }
            });
        }
    });
    Ok(())
}

type Body = Response<std::io::Cursor<Vec<u8>>>;

fn answer(mut request: Request, tables: &Tables) -> std::io::Result<()> {
    let path = request.url().split(['?', '#']).next().unwrap().to_string();
    let response = if !is_ours(&request, tables) {
        text(403, "this server answers its own pages only")
    } else if path == "/api/hello" && *request.method() == Method::Get {
        json(tables.hello.clone())
    } else if let Some(id) = path.strip_prefix("/api/session/") {
        session(&mut request, id, tables)
    } else {
        file(&path)
    };
    request.respond(response)
}

/// Whether a request comes from the pages of this server. Other sites that the browser has open
/// could send requests too.
fn is_ours(request: &Request, tables: &Tables) -> bool {
    let header = |name: &'static str| {
        request.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str().to_string())
    };
    let Some(host) = header("Host") else { return false };
    if tables.hosts.as_ref().is_some_and(|known| !known.contains(&host)) {
        return false;
    }
    let same = header("Origin").is_none_or(|origin| origin == format!("http://{host}"));
    let plain =
        *request.method() == Method::Get || header("Content-Type").is_some_and(|t| t.starts_with("application/json"));
    same && plain
}

fn session(request: &mut Request, id: &str, tables: &Tables) -> Body {
    if *request.method() != Method::Post {
        return text(405, "send requests with POST");
    }
    let mut body = String::new();
    if request.as_reader().take(LARGEST_REQUEST).read_to_string(&mut body).is_err() {
        return text(400, "the request is not text");
    }
    let session = {
        let mut all = tables.sessions.lock().unwrap();
        if !all.contains_key(id) && all.len() >= SESSIONS {
            let oldest = all.iter().min_by_key(|(_, s)| s.0).map(|(id, _)| id.clone()).unwrap();
            all.remove(&oldest);
        }
        let entry = all
            .entry(id.to_string())
            .or_insert_with(|| (Instant::now(), Arc::new(Mutex::new(Session::new(tables.library.clone())))));
        entry.0 = Instant::now();
        entry.1.clone()
    };
    let answer = session.lock().unwrap_or_else(|e| e.into_inner()).answer(&body);
    json(answer)
}

fn file(path: &str) -> Body {
    let path = if path == "/" { "/index.html" } else { path };
    let Some((name, bytes)) = FILES.iter().find(|f| f.0 == path) else {
        return if FILES.is_empty() && path == "/index.html" {
            text(200, "This build of longroad has no website in it. See docs/play.md.")
        } else {
            text(404, "there is no such page")
        };
    };
    let kind = match name.rsplit('.').next().unwrap() {
        "html" => "text/html; charset=utf-8",
        "txt" => "text/plain; charset=utf-8",
        "js" => "text/javascript",
        "css" => "text/css",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "json" | "webmanifest" => "application/json",
        "woff2" => "font/woff2",
        "wasm" => "application/wasm",
        _ => "application/octet-stream",
    };
    // The names of assets change with what is in them.
    let keep = if name.starts_with("/assets/") { "max-age=31536000, immutable" } else { "no-cache" };
    with(Response::from_data(*bytes), &[("Content-Type", kind), ("Cache-Control", keep)])
}

fn json(body: String) -> Body {
    with(Response::from_string(body), &[("Content-Type", "application/json"), ("Cache-Control", "no-store")])
}

fn text(status: u16, body: &str) -> Body {
    with(Response::from_string(body).with_status_code(status), &[("Content-Type", "text/plain; charset=utf-8")])
}

fn with(response: Body, headers: &[(&str, &str)]) -> Body {
    headers.iter().fold(response, |r, (k, v)| r.with_header(Header::from_bytes(*k, *v).unwrap()))
}

/// Opens the browser, if the system knows how.
fn open(url: &str) {
    let command = if cfg!(windows) {
        ("rundll32", vec!["url.dll,FileProtocolHandler", url])
    } else if cfg!(target_os = "macos") {
        ("open", vec![url])
    } else {
        ("xdg-open", vec![url])
    };
    let _ = std::process::Command::new(command.0)
        .args(command.1)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}
