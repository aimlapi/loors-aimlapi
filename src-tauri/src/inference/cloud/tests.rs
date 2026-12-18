#[test]
fn saved_lists_gain_missing_builtins_in_default_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("providers.json");
    let mut saved = default_providers();
    saved.retain(|p| ["openai", "anthropic", "ollama"].contains(&p.id.as_str()));
    saved.push(CloudProviderConfig {
        id: "custom-1".into(),
        name: "Mine".into(),
        ..saved[0].clone()
    });
    std::fs::write(&path, serde_json::to_string(&saved).unwrap()).unwrap();
    let ids: Vec<String> = load_cloud_providers_from(&path)
        .into_iter()
        .map(|p| p.id)
        .collect();
    let defaults: Vec<String> = default_providers().into_iter().map(|p| p.id).collect();
    assert_eq!(&ids[..defaults.len()], &defaults[..]);
    assert_eq!(ids.last().map(String::as_str), Some("custom-1"));
}

#[test]
fn image_generation_skips_chat_only_builtins() {
    let configured = |id: &str| {
        let mut p = default_providers()
            .into_iter()
            .find(|p| p.id == id)
            .unwrap();
        p.enabled = true;
        p.api_key_is_ref = true;
        p
    };
    // A chat-only built-in listed first must not receive the image prompt.
    let picked = pick_image_provider(vec![
        configured("deepseek"),
        configured("groq"),
        configured("xai"),
    ]);
    assert_eq!(picked.map(|p| p.id), Some("xai".to_string()));
    assert!(pick_image_provider(vec![configured("anthropic"), configured("openrouter")]).is_none());

    // The user's own endpoints stay eligible.
    let mut custom = configured("openai");
    custom.id = "custom-1".into();
    custom.base_url = "https://images.example.com/v1".into();
    assert_eq!(
        pick_image_provider(vec![configured("mistral"), custom]).map(|p| p.id),
        Some("custom-1".to_string())
    );

    // Local servers need no key; disabled providers are never used.
    let mut local = configured("lmstudio");
    local.api_key_is_ref = false;
    assert_eq!(
        pick_image_provider(vec![local]).map(|p| p.id),
        Some("lmstudio".to_string())
    );
    let mut off = configured("openai");
    off.enabled = false;
    assert!(pick_image_provider(vec![off]).is_none());
}

use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn local_api_context_uses_override_then_profile_then_default() {
    assert!(is_local_api_model("cloud::ollama::qwen2.5-coder:14b"));
    assert!(is_local_api_model("cloud::lmstudio::org/model"));
    assert!(!is_local_api_model("cloud::openrouter::org/model"));
    assert_eq!(local_api_context(Some(4096), 16384), 4096);
    assert_eq!(local_api_context(Some(0), 16384), 16384);
    assert_eq!(local_api_context(None, 0), DEFAULT_LOCAL_API_CONTEXT);
}

#[test]
fn parses_cloud_model_uris() {
    assert!(is_cloud_model("cloud::openai::gpt-4o"));
    assert!(!is_cloud_model("C:\\models\\qwen.gguf"));
    assert_eq!(
        parse_cloud_model("cloud::anthropic::claude-sonnet-4-5"),
        Some(("anthropic".to_string(), "claude-sonnet-4-5".to_string()))
    );
    assert_eq!(
        parse_cloud_model("cloud::ollama::qwen2.5-coder:14b"),
        Some(("ollama".to_string(), "qwen2.5-coder:14b".to_string()))
    );
    assert_eq!(parse_cloud_model("cloud::openai"), None);
}

#[test]
fn saves_and_loads_cloud_providers() {
    let tmp = std::env::temp_dir().join(format!(
        "loors-cloud-test-{}.json",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut list = default_providers();
    list[0].enabled = true;
    list[0].api_key = "${OPENAI_API_KEY}".to_string();
    save_cloud_providers_to(&tmp, &list).unwrap();
    let loaded = load_cloud_providers_from(&tmp);
    assert_eq!(loaded.len(), list.len());
    assert!(loaded[0].enabled);
    // Environment references are persisted as references, never as keys.
    assert_eq!(loaded[0].api_key, "");
    assert!(loaded[0].api_key_is_ref);
    assert_eq!(loaded[0].api_key_store, "${OPENAI_API_KEY}");
    let raw = fs::read_to_string(&tmp).unwrap();
    assert!(
        !raw.contains("keyring:"),
        "env references must not be copied into the native store"
    );
    let _ = fs::remove_file(&tmp);
}

#[test]
fn aimlapi_is_a_disabled_builtin_after_openrouter() {
    let defaults = default_providers();
    let at = |id: &str| defaults.iter().position(|p| p.id == id).unwrap();
    assert_eq!(at("aimlapi"), at("openrouter") + 1);
    let p = &defaults[at("aimlapi")];
    assert_eq!(p.name, "AI/ML API");
    assert_eq!(p.kind, "openai_compat");
    assert!(!p.enabled);
    assert!(p.api_key.is_empty() && !p.api_key_is_ref);
    let url = reqwest::Url::parse(&p.base_url).unwrap();
    assert_eq!(url.scheme(), "https");
    assert_eq!(url.host_str(), Some("api.aimlapi.com"));
    assert_eq!(url.path(), "/v1");
    assert_eq!(default_provider_env_var("aimlapi"), Some("AIMLAPI_API_KEY"));
    // Chat only: an image prompt must never be routed to it.
    let mut on = p.clone();
    on.enabled = true;
    on.api_key_is_ref = true;
    assert!(pick_image_provider(vec![on]).is_none());
}

#[test]
fn saved_lists_gain_aimlapi_without_touching_the_configured_provider() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("providers.json");
    let mut saved = default_providers();
    saved.retain(|p| p.id != "aimlapi");
    let router = saved.iter_mut().find(|p| p.id == "openrouter").unwrap();
    router.enabled = true;
    router.api_key = "${OPENROUTER_API_KEY}".into();
    router.models = vec!["org/model".into()];
    let before = router.clone();
    std::fs::write(&path, serde_json::to_string(&saved).unwrap()).unwrap();
    let loaded = load_cloud_providers_from(&path);
    let at = |id: &str| loaded.iter().position(|p| p.id == id).unwrap();
    assert_eq!(at("aimlapi"), at("openrouter") + 1);
    assert!(!loaded[at("aimlapi")].enabled);
    assert!(loaded[at("openrouter")] == before);
    assert_eq!(loaded.iter().filter(|p| p.enabled).count(), 1);
}

#[test]
fn aimlapi_model_list_keeps_chat_completion_models_only() {
    let chat = serde_json::json!({"id": "openai/gpt-4o-mini", "type": "openai/chat-completions"});
    let image = serde_json::json!({"id": "flux/schnell", "type": "openai/image-generations"});
    let untyped = serde_json::json!({"id": "some-model"});
    let ours = Some("api.aimlapi.com");
    assert!(is_listed_chat_model(ours, &chat));
    assert!(!is_listed_chat_model(ours, &image));
    assert!(!is_listed_chat_model(ours, &untyped));
    // Other hosts, including look-alikes, keep their full list.
    for other in [
        Some("openrouter.ai"),
        Some("api.aimlapi.com.example.org"),
        None,
    ] {
        assert!(is_listed_chat_model(other, &image));
        assert!(is_listed_chat_model(other, &untyped));
    }
}

#[tokio::test]
async fn provider_key_is_not_forwarded_on_redirect() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let foreign = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let foreign_addr = foreign.local_addr().unwrap();
    let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin_addr = origin.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (mut sock, _) = origin.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let n = sock.read(&mut buf).await.unwrap();
        let req = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
        let reply = format!(
            "HTTP/1.1 302 Found\r\nLocation: http://{foreign_addr}/v1/models\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        sock.write_all(reply.as_bytes()).await.unwrap();
        req
    });
    let mut p = default_providers()
        .into_iter()
        .find(|p| p.id == "aimlapi")
        .unwrap();
    p.base_url = format!("http://{origin_addr}/v1");
    p.api_key = "test-key-not-real".into();
    p.enabled = true;
    assert!(fetch_provider_models(&p).await.is_err());
    let first = server.await.unwrap();
    assert!(first.contains("authorization: bearer test-key-not-real"));
    let followed =
        tokio::time::timeout(std::time::Duration::from_millis(300), foreign.accept()).await;
    assert!(
        followed.is_err(),
        "the redirect target must never be contacted"
    );
}
