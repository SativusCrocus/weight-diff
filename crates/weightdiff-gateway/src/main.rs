use clap::Parser;
use std::net::SocketAddr;
use std::path::PathBuf;
use weightdiff_core::{compute_key_id, generate_keypair, load_signing_key};
use weightdiff_gateway::{build_router, GatewayState, X402Config};

#[derive(Debug, Parser)]
#[command(
    name = "weightdiff-gateway",
    version,
    about = "Production x402 HTTP 402 pay-per-audit gateway for Weight-Diff"
)]
struct Args {
    /// Socket address to bind (e.g. 127.0.0.1:4020)
    #[arg(long, default_value = "127.0.0.1:4020")]
    bind: SocketAddr,
    /// Optional Ed25519 signing key file (generates ephemeral key if omitted)
    #[arg(long)]
    sign_key: Option<PathBuf>,
    /// Payment recipient address advertised in HTTP 402 challenges
    #[arg(long, default_value = "0x000000000000000000000000000000000000dEaD")]
    pay_to: String,
    /// Payment network advertised in HTTP 402 challenges
    #[arg(long, default_value = "base")]
    network: String,
    /// Payment asset advertised in HTTP 402 challenges
    #[arg(long, default_value = "USDC")]
    asset: String,
    /// Required payment amount in smallest asset units (e.g. 10000 = 0.01 USDC)
    #[arg(long, default_value_t = 10_000)]
    amount_units: u64,
    /// Root directory allowed for /v1/audit/scan files
    #[arg(long, default_value = ".")]
    scan_dir: PathBuf,
    /// Optional path to append all issued receipts into a hash-chained JSONL audit ledger
    #[arg(long)]
    ledger: Option<PathBuf>,
    /// Maximum audit requests per minute per client IP (default: 120)
    #[arg(long, default_value_t = 120)]
    rate_limit_per_min: u32,
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    eprintln!("weightdiff-gateway received shutdown signal, draining in-flight requests...");
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let signing_key = match args.sign_key {
        Some(ref p) => load_signing_key(p)?,
        None => generate_keypair().0,
    };
    let key_id = compute_key_id(&signing_key.verifying_key());

    let config = X402Config {
        pay_to: args.pay_to,
        network: args.network,
        asset: args.asset,
        amount_units: args.amount_units,
        allowed_scan_dir: args.scan_dir,
        ledger_path: args.ledger,
        rate_limit_per_min: args.rate_limit_per_min,
    };

    let app = build_router(GatewayState::new(signing_key, config));
    let listener = tokio::net::TcpListener::bind(args.bind).await?;
    eprintln!(
        "weightdiff-gateway v{} listening on http://{} (key_id={})",
        env!("CARGO_PKG_VERSION"),
        args.bind,
        key_id
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}
