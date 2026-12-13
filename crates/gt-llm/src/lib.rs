pub mod backend;
pub mod config;
pub mod orchestrator;
pub mod prompts;

pub use backend::*;
pub use config::*;
pub use orchestrator::*;
pub use prompts::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_json_handles_fences_and_raw() {
        let fenced = "Sure! Here is your result:\n```json\n{\"approved\": true, \"issues\": []}\n```\n";
        let v = extract_json_payload(fenced).unwrap();
        assert_eq!(v["approved"], true);
    }

    #[test]
    fn cli_roles_price_as_zero_extra_api_credit() {
        let mut cfg = ProvidersConfig::default();
        cfg.master = RoleTarget::Cli {
            tool: CliTool::Claude,
            model: Some("claude-opus-4-6".into()),
            command: None,
            extra_args: vec![],
            timeout_secs: 180,
        };
        let table = cfg.to_pricing_table();
        assert_eq!(table.master.mode, gt_core::RoleExecutionMode::CliSubscription);
        assert_eq!(table.writer.mode, gt_core::RoleExecutionMode::ApiCredit);
    }
}
