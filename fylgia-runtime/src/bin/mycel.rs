#[tokio::main]
async fn main() -> anyhow::Result<()> {
    fylgia_runtime::run_cli().await
}
