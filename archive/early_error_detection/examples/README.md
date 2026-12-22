# Examples Directory

## Purpose
Store sample inputs and activations for training interpretability probes.

## Structure
```
examples/
├── correct_responses/         # Correct model outputs with their inputs
│   ├── math_reasoning.jsonl   # Math problem + solution pairs
│   ├── fact_verification.jsonl  # Facts + verification logic
│   └── code_generation.jsonl     # Code prompts + valid outputs
├── incorrect_responses/       # Incorrect/failing model outputs
│   ├── hallucinations.jsonl     # Made-up facts
│   ├── reasoning_failures.jsonl # Math/logic errors
│   └── safety_violations.jsonl  # Harmful content (if applicable)
└── activations/               # Saved hidden state snapshots
    ├── correct_activations/
    │   └── layer_7_head_3_correct_case.npy
    └── incorrect_activations/
        └── layer_7_head_3_error_case.npy
```

## Data Format (JSONL)
```json
{
  "id": "example_001",
  "input": "What is 27*45?",
  "output": "1215\nStep 1: ...",
  "label": "correct",
  "category": "math_reasoning",
  "metadata": {
    "tokens_generated": 15,
    "completion_time_sec": 0.823
  }
}
```

## Activation Format (NumPy)
- Shape: `(batch_size, num_layers, hidden_dim)` for forward pass
- Alternative: Dict mapping `{"layer_7.head_3": [n, d], ...}` for specific heads
