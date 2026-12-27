use std::process::Command;

#[test]
fn both_players_require_a_model_before_reading_input() {
    for player in [
        env!("CARGO_BIN_EXE_crystaply-botzone"),
        env!("CARGO_BIN_EXE_crystaply-ataxx-bot"),
    ] {
        let result = Command::new(player)
            .env_remove("CRYSTAPLY_NN_MODEL")
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains("CRYSTAPLY_NN_MODEL"));
    }
}
