"""Local models for the RSI experiments.

``LocalClient`` implements ``rsi_kit.openrouter.Client`` with Hugging Face models on a local GPU
(optionally with a LoRA adapter merged in), so P2, P4 and P5c run unchanged against a real model
at $0. ``chat_format``, ``cache`` and ``compare`` import without torch; ``hf_client`` imports torch
only when a model is loaded.
"""
