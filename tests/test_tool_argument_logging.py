from my_from_scratch_agent.agent import _redact_sensitive_arguments


def test_redacts_sensitive_fields_recursively_and_preserves_safe_arguments():
    arguments = {
        "location": "Oslo",
        "max_tokens": 200,
        "password": "test-password-value",
        "token_budget": 500,
        "nested": [
            {
                "apiKey": "test-api-key",
                "Authorization": "Bearer test-token",
                "query": "weather today",
            }
        ],
    }

    redacted = _redact_sensitive_arguments(arguments)

    assert redacted == {
        "location": "Oslo",
        "max_tokens": 200,
        "password": "[REDACTED]",
        "token_budget": 500,
        "nested": [
            {
                "apiKey": "[REDACTED]",
                "Authorization": "[REDACTED]",
                "query": "weather today",
            }
        ],
    }
    assert arguments["password"] == "test-password-value"
