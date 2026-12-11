use anyhow::Result;
use mem_core::FlashMemConfig;
use mem_server::{build_router, AppState};
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cfg_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("config.toml"));

    let cfg = if cfg_path.exists() {
        tracing::info!("loading FlashMem config from {}", cfg_path.display());
        FlashMemConfig::load(&cfg_path)?
    } else {
        tracing::warn!(
            "config {} not found; using built-in defaults",
            cfg_path.display()
        );
        FlashMemConfig::default()
    };

    let bind_addr = cfg.server.bind_addr.clone();
    let state = AppState::from_config(cfg)?;

    // Ensure RushDB vector & text indexes (1024-dim for LFM2.5-Embedding-350M)
    if let Err(e) = state.rushdb.ensure_indexes(1024).await {
        tracing::warn!("ensure_indexes deferred (RushDB not ready yet?): {}", e);
    }

    // Spawn thermal-aware Dream Daemon background loop
    state.dream.clone().spawn_background();

    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    tracing::info!("FlashMem listening on http://{}", bind_addr);
    axum::serve(listener, app).await?;
    Ok(())
}
