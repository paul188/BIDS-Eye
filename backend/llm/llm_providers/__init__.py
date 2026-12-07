"""
backend/llm/llm_providers/
--------------------------
The provider adapters behind llm_client.llm_generate: base.py holds what they
share (request, result, model capabilities, the Provider interface), and each
other module one adapter `type` of llm_config.yaml with its SDK's mechanics.
"""
