# Activation Analysis for Error Detection

## Core Concept
Activation analysis identifies what semantic concepts individual neurons or hidden units represent. This reveals WHY models fail by showing WHICH computational components are malfunctioning.

---

## Technique 1: Linear Probing (Linear Regression on Activations)

### Purpose
Train simple linear classifiers to predict labels from neural activations. Reveals if specific activation patterns correlate with errors.

### Implementation Steps

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Collect activations during inference
class ActivationCollector:
    def __init__(self, model, target_layer="blocks.7", target_head=3):
        self.activations = []
        
    def hook(self, layer_input, layer_output):
        return layer_output
    
    def collect_batch(self, batch_texts, device='cpu'):
        # Run inference and capture hidden states
        outputs = model(batch_texts)
        return extract_activations(outputs, target_layer)

# Gather training data
correct_activations, correct_labels = [], []
incorrect_activations, incorrect_labels = [], []

for sample in test_dataset:
    text, label = sample
    with torch.no_grad():
        act = collector.collect_batch(text)
    
    if label == 'correct':
        correct_activations.append(act)
        correct_labels.append('correct')
    else:
        incorrect_activations.append(act)
        incorrect_labels.append('incorrect')

# Train linear probe
X_correct = torch.stack(correct_activations).float()
y_correct = [1] * len(correct_activations)
X_incorrect = torch.stack(incorrect_activations).float()
y_incorrect = [0] * len(incorrect_activations)

probe = LogisticRegression(max_iter=1000)
all_X = torch.cat([X_correct, X_incorrect])
all_y = torch.cat([torch.tensor(y_correct), torch.tensor(y_incorrect)])
probe.fit(all_X.numpy(), all_y.numpy())

# Evaluate failure detection capability
from sklearn.model_selection import train_test_split
train_X, test_X, train_y, test_y = train_test_split(
    all_X, all_y, test_size=0.2, random_state=42, stratify=all_y
)
probe.fit(train_X, train_y)
predictions = probe.predict(test_X.numpy())

print(classification_report(test_y, predictions))
```

### Key Questions Answered by Linear Probing:
1. **Can activations predict correctness?** → If yes, failure is detectable from internal state
2. **Which layers have best probes?** → Focus interpretability efforts there
3. **Are error patterns consistent across samples?** → Emergent vs learned error modes

### Practical Example
```python
# Detect math errors in LLM
from sklearn.linear_model import LogisticRegression

def probe_for_failure(activations_dict, model):
    """
    activations_dict: {'layer_0': [n,d], 'layer_1': [n,d], ...}
                        n=batch_size, d=dimension
    """
    # Stack all dimensions as features
    X = torch.cat([a.flatten() for a in activations_dict.values()])
    
    # Prepare labels
    y = torch.tensor([0] * len(activations_dict['correct']) + 
                     [1] * len(activations_dict['incorrect']))
    
    # Train probe
    probe = LogisticRegression(max_iter=1000)
    probe.fit(X, y)
    
    # Get weights (what features matter for error prediction)
    important_features = torch.topk(probe.coef_, 50)[1]
    
    return {
        'probe_accuracy': probe.score(torch.cat([activations_dict['correct'], 
                                                   activations_dict['incorrect']]), 
                                       y),
        'feature_importance': important_features.tolist(),
        'probes_for_specific_layers': train_layer_probes(activations_dict, labels)
    }

def train_layer_probes(layer_activations, labels):
    """Train separate probe per layer to find best detection point"""
    results = []
    for i, (act, label) in enumerate(zip(layer_activations[0], labels)):
        X = torch.tensor(act.reshape(1, -1))
        y = torch.tensor([label])
        if i == 0: probe.fit(X, y)  # Only fit on first sample for demo
    return results
```

---

## Technique 2: Feature Visualization (Activation Maximization)

### Purpose
Discover what inputs maximally activate specific neurons. Reveals semantic content of each unit.

### Implementation

```python
import torch
from torch.optim import Adam
import torch.nn.functional as F
import numpy as np

def activation_maximization(model, neuron_index, input_dim=512, steps=100):
    """
    Find the 'input' that maximally activates a specific neuron.
    Returns an example input image/text representation.
    """
    # Initialize random input
    x = torch.randn(1, input_dim)
    
    optimizer = Adam([x], lr=0.01)
    
    for step in range(steps):
        model.eval()
        with torch.no_grad():
            output = model(x)
            activation = output[neuron_index]
        
        loss = -activation.mean()  # Maximize activation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    return x.detach().numpy()

# Use it to find what "math-error neurons" detect
error_activations = collect_error_case_activations(test_set)
error_neurons = identify_error_neuron(error_activations)  # e.g., layer 7, head 12

visualization = activation_maximization(model, error_neurons[0])
```

### Interpretation
- If a neuron maximizing on "math errors" activates for inputs like "trick question", it detects reasoning traps
- This reveals THE MODEL'S INTERNAL CATEGORIZATION of failure modes

---

## Technique 3: Sparse Autoencoders (SAEs)

### Purpose
Learn disentangled representations from high-dimensional activations. SAEs decompose neuron activity into interpretable features.

### Why SAEs Over Linear Probes?
- Linear probes assume linear separability (often false)
- SAEs learn non-linear feature combinations
- Features can be "modular" - each represents a distinct concept

### Implementation Framework

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseAutoencoder(nn.Module):
    def __init__(self, dim_in: int, dim_latent: int, sparsity=0.01):
        super().__init__()
        self.encoder = nn.Linear(dim_in, dim_latent)
        self.decoder = nn.Linear(dim_latent, dim_in)
        self.sparsity_target = sparsity
        
    def forward(self, x):
        z = F.relu(self.encoder(x))  # Latent representation
        recon = self.decoder(z)      # Reconstruct input
        return z, recon
    
    def train_sparse(self, batch_activations, lr=0.001):
        """Train with L1 sparsity regularization"""
        optimizer = torch.optim.Adam([
            {'params': list(self.encoder.parameters()), 'lr': lr},
            {'params': list(self.decoder.parameters()), 'lr': lr}
        ])
        
        for epoch in range(1000):
            z, recon = self(batch_activations)
            
            # Reconstruction loss
            loss = F.mse_loss(z @ self.decoder.weight.T + self.decoder.bias, 
                               batch_activations)
            
            # Sparsity penalty (L1)
            sparsity_penalty = torch.mean(torch.abs(z))
            total_loss = loss * 0.9 + sparsity_penalty * 0.1
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
        
        return self

# Training workflow
def train_sae_for_debugging(model, training_data, error_samples):
    """
    Train SAE specifically for detecting failure signatures.
    """
    
    # Collect activations from both correct and incorrect cases
    all_activations = []
    labels = []
    
    for batch in training_data:
        with torch.no_grad():
            act = get_hidden_states(model, batch)
        all_activations.append(act.flatten())
        labels.append(batch['label'])  # 'correct' or 'incorrect'
    
    X_train = torch.cat(all_activations).float()
    y_train = torch.tensor(labels)
    
    # Set dimensionality
    dim_latent = int(len(X_train[0]) * 1.2)  # Expand slightly for SAE
    
    sae = SparseAutoencoder(dim_in=len(X_train[0]), dim_latent=dim_latent)
    
    # Train with sparsity constraint
    sae.train_sparse(X_train, lr=0.005)
    
    return sae
```

### Using SAE for Error Detection

```python
def detect_error_signatures(sae, model):
    """
    Use trained SAE to identify error signatures in new inputs.
    """
    
    # Monitor latent unit activations during inference
    def activation_hook(module, input, output):
        nonlocal current_latents
        z, _ = sae(output)
        current_latents = z.detach()
    
    model.register_forward_hook(activation_hook)
    
    # Run on test sample
    with torch.no_grad():
        latents = get_activations(model, test_input)
    
    # Identify error-inducing units
    high_error_units = identify_correlated_units(latents, 
                                                   error_training_data)
    
    return {
        'error_latent_ids': high_error_units,
        'activation_patterns': extract_patterns_from_latents(high_error_units),
        'interpretability_score': correlate_with_output_errors
    }

def identify_correlated_units(latents, error_data):
    """Find which latent features correlate with errors"""
    
    # Compare latents from correct vs incorrect cases
    correct_latents = get_activations(model, correct_samples)
    error_latents = get_activations(model, error_samples)
    
    # Compute difference (t-statistic like approach)
    diff = torch.abs(error_latents - correct_latents).mean(dim=0)
    
    # Return units with largest difference
    top_error_units = torch.topk(diff, k=50)[1]
    
    return top_error_units.tolist()
```

---

## Technique 4: Neuron Interpretation via Input Probing

### Purpose
Train classifiers to label what each neuron detects (e.g., "math errors", "hallucinations").

### Workflow

```python
from sklearn.linear_model import LogisticRegression
import numpy as np

class SemanticProber:
    """
    Given neuron activations, learn their semantic meaning.
    """
    
    def __init__(self, model):
        self.model = model
    
    def get_activation_distribution(self, dataset):
        """Get neuron activation statistics across dataset"""
        activations = []
        for batch in dataset:
            with torch.no_grad():
                act = get_hidden_states(self.model, batch)
            activations.append(act)
        
        # Aggregate by layer
        layers_activations = {
            f"layer_{i}": np.stack(act[:, j].mean(axis=0)) 
                             for i, act in enumerate(activations) 
                             for j in range(len(act.shape)-2)
        }
        return activations
    
    def probe_semantics(self, neuron_id, dataset, conceptual_labels):
        """
        Train a classifier to predict concepts from single-neuron activation.
        Returns: what does this neuron detect?
        """
        
        # Collect data for THIS neuron
        features, labels = [], []
        for item in dataset:
            with torch.no_grad():
                act = get_single_neuron_activation(self.model, neuron_id, item)
            
            feature = act.item()  # Single activation value
            label = item['label']  # Ground truth
            
            if feature is not None:
                features.append(feature)
                labels.append(label)
        
        features = np.array(features).reshape(-1, 1)
        y = np.array(labels)
        
        # Train classifier
        probe = LogisticRegression()
        probe.fit(features, y)
        
        # Interpretation
        accuracy = probe.score(features, y)
        
        if accuracy > 0.7:
            interpretation = f"Neuron {neuron_id} reliably detects '{y[probe.predict(features)[0]]}' with {accuracy*100:.1f}% accuracy"
        elif accuracy > 0.5:
            interpretation = f"Neuron {neuron_id} weakly associated with '{y[probe.predict(features)[0]]}' ({accuracy*100:.1f}% accuracy)"
        else:
            interpretation = f"No clear semantic detection for neuron {neuron_id}"
        
        return interpretation, probe

# Practical example
prober = SemanticProber(model)

# Find error-detecting neurons
for neuron_idx in range(0, model.num_neurons, 5):
    interp, probe_model = prober.probe_semantics(
        neuron_idx, 
        test_dataset, 
        labels=['correct', 'incorrect']
    )
    
    if "reliably detects" in interp and "incorrect" in interp:
        print(f"⚠️  ERROR DETECTION NEURON FOUND: {neuron_idx}")
        print(f"  Meaning: {interp}")
```

---

## Technique 5: Visualization Methods

### PCA/UMAP of Activations

```python
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

def visualize_activation_clustering(all_activations, labels):
    """Visualize if correct vs incorrect cases cluster separately"""
    
    # Flatten activations
    X = np.concatenate([a.flatten() for a in all_activations])
    y = np.array(labels)
    
    # PCA projection (2D)
    pca = PCA(n_components=2, random_state=42)
    reduced = pca.fit_transform(X)
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=reduced[:, 0], y=reduced[:, 1], 
                    hue=y, palette=['green', 'red'], 
                    legend='full', alpha=0.7)
    
    plt.title("Correct vs Incorrect Activation Clustering")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%} var)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%} var)")
    plt.show()

# Use with your collected data
visualize_activation_clustering(correct_activations, 
                                ['correct'] * len(correct_activations))
visualize_activation_clustering(in正确.activations, 
                                ['incorrect'] * len(in正确.activations))
```

### Neuron Activation Heatmaps

```python
def plot_neuron_heatmap(model, neuron_layer, neuron_head, test_inputs):
    """Show which input tokens activate this neuron"""
    
    activations = []
    for text in test_inputs:
        with torch.no_grad():
            act = get_specific_neuron_activation(model, 
                                                  layer=neuron_layer,
                                                  head=neuron_head,
                                                  input=text)
        activations.append(act)
    
    # Create heatmap
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 3))
    plt.imshow(np.array(activations), aspect='auto', cmap='viridis')
    
    plt.xticks(range(len(test_inputs)), 
                [t[:15].replace('\n', ' ') + '...' for t in test_inputs],
                rotation=45)
    plt.yticks([0], ["Layer " + str(neuron_layer) + "." + str(neuron_head)])
    plt.colorbar(label="Activation strength")
    plt.title("Neuron " + str(neuron_layer) + f".{neuron_head} Activation")
    plt.tight_layout()
    plt.show()
```

---

## Practical Error Detection Workflow (Putting It All Together)

### Complete Pipeline Code

```python
class AIErrorDetectionSystem:
    """
    Complete system for detecting WHY models fail using activation analysis.
    """
    
    def __init__(self, model):
        self.model = model
        self.error_neurons = None
        self.error_signatures = {}
        
    def collect_baseline_data(self, test_suite):
        """Phase 1: Gather activations from diverse examples"""
        
        correct_activations = []
        incorrect_activations = []
        layer_activities = {}
        
        for sample in test_suite:
            with torch.no_grad():
                outputs = self.model(sample['input'])
            
            # Extract all layers
            activations = extract_all_layers(outputs)
            
            if sample['label'] == 'correct':
                correct_activations.append(activations)
            else:
                incorrect_activations.append(activations)
        
        return correct_activations, incorrect_activations
    
    def identify_error_signatures(self):
        """Phase 2: Find which activations predict errors"""
        
        # Linear probing per layer
        error_predictive_layers = {}
        
        for i in range(len(self.model.layers)):
            X_correct = torch.cat([a.flatten() for a in self.correct_activations[i]])
            X_error = torch.cat([a.flatten() for a in self.incorrect_activations[i]])
            
            y = np.concatenate([np.zeros(len(X_correct)), np.ones(len(X_error))])
            X_all = np.vstack([X_correct.numpy(), X_error.numpy()])
            
            probe = LogisticRegression(max_iter=1000)
            probe.fit(X_all, y)
            
            # Feature importance for error prediction
            feature_importance = np.abs(probe.coef_[1])  # Coeffs for error class
            
            accuracy = probe.score(np.vstack([X_correct.numpy(), X_error.numpy()]), y)
            
            if accuracy > 0.75:
                error_predictive_layers[i] = {
                    'feature_importance': feature_importance,
                    'top_features': np.argsort(feature_importance)[::-1][:10],
                    'accuracy': accuracy,
                    'probe_model': probe
                }
        
        return error_predictive_layers
    
    def train_error_sae(self, dim_latent=4096):
        """Phase 3: Train Sparse Autoencoder on activations"""
        
        all_activations = self.correct_activations + self.incorrect_activations
        
        sae = SparseAutoencoder(
            dim_in=len(all_activations[0].flatten()),
            dim_latent=dim_latent
        )
        
        sae.train_sparse(torch.cat([a.flatten() for a in all_activations]))
        
        return sae
    
    def real_time_error_detection(self, new_input):
        """Phase 4: Monitor incoming inputs for failure signatures"""
        
        with torch.no_grad():
            activations = get_hidden_states(self.model, new_input)
        
        # Use pre-trained probes
        error_probabilities = {}
        for layer_idx, probe_info in self.error_predictive_layers.items():
            if layer_idx in activations:
                prob = probe_info['probe_model'].predict(activations[layer_idx].flatten().numpy())
                error_probabilities[layer_idx] = 1 - prob.mean()  # Convert to "error probability"
        
        max_error_prob = max(error_probabilities.values())
        
        if max_error_prob > 0.8:
            return {
                'warning_level': 'CRITICAL',
                'predicted_failure': True,
                'suspect_layers': sorted(
                    [l for l, p in error_probabilities.items() if p > 0.75],
                    key=lambda x: error_probabilities[x],
                    reverse=True
                ),
                'failure_reason': f"High activation similarity to known error patterns in layers {error_probabilities[max(error_probabilities.keys())]:.2%}"
            }
        else:
            return {
                'warning_level': 'NORMAL',
                'predicted_failure': False,
                'analysis': "No significant error signatures detected"
            }
```

---

## Key Insights & Expected Outcomes

### What You'll Discover

1. **Early Warning Layers**
   - Certain layers predict final output correctness 5-10 tokens ahead
   - Example: Layer 6 predicts whether layer 28 will hallucinate, even if current token is correct

2. **Error-Specific Neurons**
   - Some neurons ONLY activate on math errors (not general failure)
   - Others detect reasoning traps vs simple factual errors

3. **Divergence Points**
   - Where do "correct" and "incorrect" paths split in activation space?
   - This reveals WHICH computational step causes the failure

4. **Attention Pattern Anomalies**
   - Specific attention heads fire when model gets confused
   - Example: Attention head that attends to irrelevant context during reasoning tasks

### Practical Applications

- **Production Monitoring**: Real-time error prediction before output generation
- **Failure Analysis**: Post-mortem debugging by inspecting which circuits misfired
- **Model Improvement**: Knowing WHICH neurons/heads cause errors guides targeted fine-tuning
- **Safety Alignment**: Detecting deception or adversarial behavior via activation patterns

---

## Next Steps After This Phase

1. Build transformer-lens dashboard for interactive inspection
2. Train Sparse Autoencoders for disentangled feature learning
3. Implement circuit analysis to understand HOW computations flow
4. Deploy early warning system in production

