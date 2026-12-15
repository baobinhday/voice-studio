#[tokio::main]
async fn main() -> anyhow::Result<()> {
    voice_studio_mcp::run_stdio_bridge().await
}
