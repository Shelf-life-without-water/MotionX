# Release scope

This is a source refactor targeting the fixed 15,000-update K8 checkpoint. It is not a newly trained model and has not replaced any active server job.

The field, coefficient conversion, learned head layers, checkpoint parameter names, center readout, backbone numerical methods and metric operators retain the recorded operations. Comments/docstrings and unused command-line/video interfaces are removed. The training target capture is inserted directly into the loader, eliminating runtime `inspect`/`exec` patching.

The evaluation-only coefficient diagnostics are excluded. They are not model inputs or optimization losses; their large-tensor quantile reductions previously caused evaluation failures. The representation and RGB predictions remain unchanged by their removal.

The portable trainer is a new execution entry point. It follows the recorded model/objective, original indexed sample stream and 15K schedule. It does not claim exact replay of historical optimizer trajectories across hardware, kernel choices, software versions or changed checkpoint serialization. Historical checkpoints are not silently accepted as resumable optimizer state by this trainer.

The 15K inference loader is strict about model and frozen VAE identities. No weights or data are bundled. Full model loading and end-to-end GPU equivalence could not be executed in the packaging environment; the actual checkpoint and pretrained backbone were not available there. Check GPU imports with `scripts/check_environment.py` and compare a small fixed set of floating-point outputs against the historical evaluator before replacing a production evaluation.

Local validation is recorded in `VALIDATION.json`. It covers Python syntax, comment removal, source packaging, checkpoint layout and CPU comparisons of representation outputs/gradients. It does not certify a complete 15K retraining run.
