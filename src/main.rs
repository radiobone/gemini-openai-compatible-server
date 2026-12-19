use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use tokio::net::TcpListener;

use gemini_openai_compatible_server::config::{load_config, LoadConfigOverrides};
use gemini_openai_compatible_server::gemini::GeminiWebClient;
use gemini_openai_compatible_server::server::{create_router, format_startup_summary};

#[derive(Debug, Parser)]
#[command(
    name = "gemini-openai-compatible-server",
    about = "OpenAI-compatible HTTP proxy for Gemini Web (gemini.google.com)"
)]
struct Cli {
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

    let overrides = LoadConfigOverrides {
        host: cli.host,
        port: cli.port,
        har_path: cli.har,
        authuser: cli.authuser,
        env_file: cli.env_file,
        gemini_base_url: None,
    };

    let config = load_config(overrides)?;
    let client = Arc::new(GeminiWebClient::new(&config).map_err(|e| e.to_string())?);
    let authenticated = client.has_credentials();
    let log_level = config.log_level.clone();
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
