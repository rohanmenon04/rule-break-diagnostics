# Mechanistic Interpretability: Circuit Analysis

## Core Concept
Mechanistic interpretability seeks to understand the computational structure of neural networks by identifying "circuits" - chains of computations that implement specific functions.

---

## Technique 1: Subspace Search for Input Differences (Circuit Discovery)

### Purpose
Find specific neurons whose activation differences correlate with output changes.

### Why This Matters
- Identifies WHICH neurons matter for a given computation
- Reveals the "computation graph" behind model behavior
- Helps debug by showing exactly which parts of the network are wrong

### Implementation

```python
import torch
import numpy as np
from collections import defaultdict

class CircuitAnalyzer:
    """
    Discover computational circuits in transformer models.
    """
    
    def __init__(self, model):
        self.model = model
        self.layer_hooks = {}
        
    def collect_layer_activations(self, inputs, labels):
        """
        Collect activations across all layers for a batch.
        Returns: {layer_idx: [batch_size, hidden_dim]}
        """
        
        activations_dict = {}
        
        # Register hooks to capture activations
        def activation_hook(module, input, output):
            if hasattr(module, 'in_features'):
                layer_idx = list(self.model.children()).index(module)
                if layer_idx not in ['input_layer']:
                    activations_dict[layer_idx] = output.detach().cpu()
        
        self.model.register_forward_hook(activation_hook)
        
        with torch.no_grad():
            for input_batch, target in zip(inputs, labels):
                output = self.model(input_batch)
                
                # Manually trace if hook didn't capture
                for i in range(0, len(self.model.layers), 12):
                    if hasattr(self.model, 'layers'):
                        intermediate = self.model.layers[i](output)
                        activations_dict[i] = intermediate.detach().cpu()
        
        return activations_dict
    
    def find_error_detecting_neurons(self, correct_activations, error_activations):
        """
        Find neurons that activate differently on correct vs error cases.
        These are candidates for error detection circuits.
        """
        
        # Stack all activations (batch dimension first)
        correct_all = torch.cat(correct_activations) if isinstance(correct_activations[0], list) else correct_activations
        error_all = torch.cat(error_activations) if isinstance(error_activations[0], list) else error_activations
        
        # Compute mean difference per neuron across samples
        neuron_diffs = {}
        
        for layer_idx in range(min(len(correct_all), len(error_all))):
            correct_layer = correct_all[layer_idx]  # [batch, hidden_dim]
            error_layer = error_all[layer_idx]
            
            # Mean absolute difference across batch dimension
            mean_diff = torch.abs(correct_layer.mean(dim=0) - error_layer.mean(dim=0))
            
            neuron_diffs[layer_idx] = {
                'neuron': range(correct_layer.shape[1]),
                'mean_diff': mean_diff.cpu().numpy()
            }
        
        return neuron_diffs
    
    def identify_top_error_neurons(self, neuron_diffs, threshold_percentile=95):
        """
        Return the top N neurons most likely to detect errors.
        """
        
        all_neurons = []
        
        for layer_idx, info in neuron_diffs.items():
            sorted_indices = np.argsort(info['mean_diff'])[::-1]  # Top first
            top_k = sorted_indices[:int(len(sorted_indices) * threshold_percentile / 100)]
            
            for neuron in top_k:
                all_neurons.append({
                    'layer': layer_idx,
                    'head': neuron,
                    'diff_score': info['mean_diff'][neuron],
                    'activation_pattern': self.model.layers[layer_idx].in_features[neuron] if hasattr(self.model.layers[layer_idx], 'in_features') else None
                })
        
        # Sort by diff score (descending)
        all_neurons.sort(key=lambda x: x['diff_score'], reverse=True)
        
        return all_neurons[:100]  # Top 100 candidates
    
    def analyze_attention_circuits(self):
        """
        Discover attention-based computation circuits.
        Focuses on attention heads that attend to specific token positions.
        """
        
        circuit_candidates = []
        
        # For each layer and head
        for layer_idx in range(len(self.model.layers)):
            for head_idx in range(16):  # Assuming 16 heads per layer
            
                # Get attention pattern (query-key attention map)
                with torch.no_grad():
                    attn_weights = self.model.get_attention_weights(layer_idx, head_idx)
                
                # Check for "hard attention" patterns (focused on few positions)
                top_k_indices = np.argsort(attn_weights[0])[-3:]
                top_k_scores = attn_weights[0][top_k_indices]
                
                concentration = sum(top_k_scores) / attn_weights[0].sum()
                
                if concentration > 0.5:  # Highly focused attention
                    circuit_candidates.append({
                        'layer': layer_idx,
                        'head': head_idx,
                        'attention_focus': top_k_indices.tolist(),
                        'concentration': concentration
                    })
        
        return circuit_candidates

# Usage example
analyzer = CircuitAnalyzer(model)

# Collect activations
correct_activations, error_activations = [model(input)[:512] for input in correct_samples], \
                                          [model(input)[:512] for input in error_samples]

# Find error-detecting neurons
neuron_candidates = analyzer.find_error_detecting_neurons(
    correct_activations, 
    error_activations
)

top_error_detectors = analyzer.identify_top_error_neurons(neuron_candidates, threshold_percentile=99)

print("\n=== Top Error-Detecting Neurons ===")
for neuron in top_error_detectors[:10]:
    print(f"Layer {neuron['layer']}, Head {neuron['head']}")
    print(f"  Activation difference score: {neuron['diff_score']:.4f}")
