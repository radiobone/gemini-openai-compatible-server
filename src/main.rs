use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use tokio::net::TcpListener;

use gemini_openai_compatible_server::auth::apply_auth_flag;
use gemini_openai_compatible_server::config::{load_config, LoadConfigOverrides};
use gemini_openai_compatible_server::gemini::GeminiWebClient;
use gemini_openai_compatible_server::server::{create_router, format_startup_summary};

#[derive(Debug, Parser)]
#[command(
    name = "gemini-openai-compatible-server",
    about = "OpenAI-compatible HTTP proxy for Gemini Web (gemini.google.com)"
)]
struct Cli {
    /// Set and save Gemini cookie to .env (or --env-file), then start the server.
    /// Pass a Cookie header, cURL command, JSON export, file path, `-` for stdin,
    /// or omit the value to paste interactively.
    #[arg(long, value_name = "COOKIE")]
    auth: Option<Option<String>>,

    /// Port to bind the HTTP server on
    #[arg(short = 'p', long)]
    port: Option<u16>,

    /// Host interface to bind the HTTP server on
    #[arg(long)]
    host: Option<String>,

    /// Path to a HAR file for session/authuser extraction
    #[arg(long)]
    har: Option<PathBuf>,

    /// Google multi-account slot index (0 = /app, 1 = /u/1/app, etc.)
    #[arg(long)]
    authuser: Option<u32>,

    /// Path to a custom .env file
    #[arg(long = "env-file")]
    env_file: Option<PathBuf>,
}

#[cfg(unix)]
async fn shutdown_signal(mut sigterm: tokio::signal::unix::Signal) -> &'static str {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    let terminate = async {
        let _ = sigterm.recv().await;
    };

    tokio::select! {
        _ = ctrl_c => "SIGINT",
        _ = terminate => "SIGTERM",
    }
}

#[cfg(not(unix))]
async fn shutdown_signal() -> &'static str {
    let _ = tokio::signal::ctrl_c().await;
    "SIGINT"
}

async fn run() -> Result<(), String> {
    let cli = Cli::parse();
    let cwd = std::env::current_dir().map_err(|e| format!("Failed to determine cwd: {e}"))?;

    let auth_result = if let Some(auth_opt) = cli.auth {
        Some(apply_auth_flag(
            auth_opt.as_deref(),
            cli.env_file.as_deref(),
            &cwd,
        )?)
    } else {
        None
    };

    let overrides = LoadConfigOverrides {
        host: cli.host,
        port: cli.port,
        cookie: auth_result.as_ref().map(|r| r.cookie_header.clone()),
        har_path: cli.har,
        authuser: cli.authuser,
        env_file: cli.env_file,
        gemini_base_url: None,
    };

    let config = load_config(overrides)?;
    let log_level = config.log_level.clone();

    if log_level != "silent" {
        if let Some(ref saved) = auth_result {
            for line in saved.format_summary_lines(&cwd) {
                println!("{line}");
            }
        }
    }

    let client = Arc::new(GeminiWebClient::new(&config).map_err(|e| e.to_string())?);
    let authenticated = client.has_credentials();
    let bind_host = config.host.clone();
    let bind_port = config.port;

    let listener = TcpListener::bind((bind_host.as_str(), bind_port))
        .await
        .map_err(|e| format!("Failed to bind {bind_host}:{bind_port}: {e}"))?;
    let addr = listener
        .local_addr()
        .map_err(|e| format!("Failed to read bound socket address: {e}"))?;

    // Register SIGTERM handler BEFORE printing startup summary so immediate SIGTERM shuts down cleanly.
    #[cfg(unix)]
    let sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|e| format!("Failed to install SIGTERM handler: {e}"))?;

    if log_level != "silent" {
        println!("{}", format_startup_summary(&config, addr, authenticated));
    }

    let router = create_router(client, config);

    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            #[cfg(unix)]
            let sig = shutdown_signal(sigterm).await;
            #[cfg(not(unix))]
            let sig = shutdown_signal().await;
            if log_level != "silent" {
                println!("Received {sig}, shutting down server...");
            }
        })
        .await
        .map_err(|e| format!("Server error: {e}"))?;

    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("Failed to start server: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_auth_flag_in_all_forms() {
        let bare = Cli::try_parse_from(["server", "--auth"]).unwrap();
        assert_eq!(bare.auth, Some(None));

        let bare_before_flag =
            Cli::try_parse_from(["server", "--auth", "--port", "8080", "--authuser", "1"]).unwrap();
        assert_eq!(bare_before_flag.auth, Some(None));
        assert_eq!(bare_before_flag.port, Some(8080));
        assert_eq!(bare_before_flag.authuser, Some(1));

        let inline = Cli::try_parse_from([
            "server",
            "--auth",
            "__Secure-1PSID=abc; __Secure-1PSIDTS=def",
            "--authuser",
            "2",
        ])
        .unwrap();
        assert_eq!(
            inline.auth,
            Some(Some("__Secure-1PSID=abc; __Secure-1PSIDTS=def".to_string()))
        );
        assert_eq!(inline.authuser, Some(2));

        let equals = Cli::try_parse_from(["server", "--auth=__Secure-1PSID=abc"]).unwrap();
        assert_eq!(equals.auth, Some(Some("__Secure-1PSID=abc".to_string())));

        let stdin_dash = Cli::try_parse_from(["server", "--auth", "-"]).unwrap();
        assert_eq!(stdin_dash.auth, Some(Some("-".to_string())));

        let empty_explicit = Cli::try_parse_from(["server", "--auth", ""]).unwrap();
        assert_eq!(empty_explicit.auth, Some(Some(String::new())));

        let omitted = Cli::try_parse_from(["server", "--port", "4000"]).unwrap();
        assert_eq!(omitted.auth, None);
        assert_eq!(omitted.port, Some(4000));
    }
}
