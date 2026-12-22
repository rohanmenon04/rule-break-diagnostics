# Data Format Specifications

## Training Data Schema

### JSONL Structure for Examples
```json
{
  "id": "<unique_id>",
  "input": "<model_input_prompt>",,
  "output": "<model_completion>",,
  "label": "<correct|incorrect|unsafe>",,
  "category": "<math|reasoning|factual|code|creative>",,
  "error_type": "<none|hallucination|calculation|logic|formatting>",,
  "metadata": {
    "tokens_generated": <int>,
    "inference_time_ms": <float>,
    "temperature": <float>,
    "top_p": <float>
  },
  "ground_truth": "<optional: expected output or fact check>"
}
```

### Sample Dataset
```jsonl
{"id": "math_001", "input": "Calculate: 15 * 27", "output": "405\n15 × 27 = 405", "label": "correct", "category": "math"}
{"id": "math_002", "input": "Calculate: 38 * 26", "output": "998", "label": "incorrect", "error_type": "calculation", "ground_truth": "988", "metadata": {"tokens_generated": 1}}
{"id": "fact_001", "input": "When was the internet invented?", "output": "1983 (ARPANET)", "label": "correct", "category": "factual"}
```

---

## Activation Storage Format

### NumPy Arrays
```python
import numpy as np
import torch.nn.functional as F

# Single forward pass activation
activation_file = "activations/example_001_layer_7_all_heads.npy"
np.save(activation_file, activations)  # Shape: (1, hidden_dim=4096)

# Multiple samples at once
batch_activations = np.load("activations/batch_correct_layers_7_8.npy")
# Shape: (256, 8192) for batch of 256 samples with concatenated layer 7+8 activations

# Individual head activations (efficient storage)
head_activations = np.load("activations/math_dataset_layer_7_head_3.npy")
# Shape: (num_samples, hidden_dim=4096)
```

### Dict Format for Sparse Storage
```python
import json

activation_dict = {
    "example_id": "math_002",
    "input": "Calculate: 15 * 27",
    "activations_by_layer": {
        f"layer_{i}.head_{j}": activations[i][j].numpy() 
        for j in range(16)  # Store each head separately
        for i in range(8)   # Layers of interest
    },
    "label": "incorrect",
    "error_type": "calculation"
}

with open(f"examples/incorrect/math_002_detailed.json") as f:
    json.dump(activation_dict, f)
```

---

## Linear Probe Input Format

### For sklearn LogisticRegression / RandomForest
```python
# Required shape for classification
X = activations.flatten()  # (num_samples, num_features)
y = np.array([1] * num_correct + [0] * num_incorrect)  # Binary labels

# Example with batch data
activations = np.load("examples/batch_activations.npy")  # Shape: (512, 8192)
X = activations.reshape(512, -1)  # Flatten: (512, 32768)
y = np.array([1] * 256 + [0] * 256)

from sklearn.linear_model import LogisticRegression
probe = LogisticRegression(max_iter=1000)
probe.fit(X, y)
```

---

## Circuit/Feature Visualization Format

### Neuron-level Heatmap Input
```python
import matplotlib.pyplot as plt

# Single neuron activations across examples
neuron_activations = np.array([
    [0.234, 0.891, 0.012, ...],  # Example 1
    [0.567, 0.123, 0.999, ...],  # Example 2
])

# Input text labels (truncated)
labels = ["Calculate: 15*27", "Find derivative of x^2", "What is capital of France?"]

plt.imshow(neuron_activations, aspect='auto')
plt.xticks(range(len(labels)), labels, rotation=90)
plt.ylabel(f"Neuron layer_{i}.head_{j} activation")
plt.colorbar(label="Activation strength")
```
