# Reports Directory

## Purpose
Store analysis results, visualizations, and interpretation findings from activation analysis.

---

## Report Types

### 1. Linear Probe Analysis (`linear_probe_reports/`)

#### Files Generated:
```
linear_probe_reports/
├── layer_7_probe_results.json      # Probe accuracy, feature importance
├── error_pattern_ranking.csv       # Top features distinguishing errors
└── probe_comparison_summary.md     # Comparison across layers
```

#### Expected Content:
```json
{
  "analysis_date": "2024-XX-XX",
  "model_version": "llama-3.1-8b-instruct",
  "probe_accuracy": {
    "layer_7": 0.89,
    "layer_8": 0.76,
    "layer_12": 0.52
  },
  "top_error_features": [
    {"feature_idx": 1234, "importance_score": 0.234, "interpretation": "activates strongly on calc errors"},
    {"feature_idx": 5678, "importance_score": 0.198, "interpretation": "detects reasoning shortcuts"}
  ],
  "probe_confidence": 0.91
}
```

---

### 2. Visualization Outputs (`visualizations/`)

#### Files Generated:
```
visualizations/
├── activation_pca_scatter.png           # Correct vs incorrect clustering
├── neuron_activation_heatmaps.png       # Token-by-token activation patterns
├── attention_circuit_viz.jpg            # Highlighted attention heads
└── error_detection_timeline.svg         # Where errors first manifest
```

#### Visualization Types:
- **PCA/T-SNE plots**: 2D projection of activations showing separation
- **Neuron heatmaps**: Which input tokens activate specific neurons
- **Attention visualization**: Which output positions attend to which input tokens

---

### 3. Circuit Analysis (`circuit_findings/`)

#### Files Generated:
```
circuit_findings/
├── discovered_circuits.json      # Identified computation pathways
├── error_circuit_interpretations.md   # What errors look like in circuit terms
└── neuron_semantic_descriptions.txt    # What each important neuron "detects"
```

#### Circuit Description Format:
```json
{
  "circuit_id": "calc_error_detection",
  "description": "Neural pathway that detects calculation errors in math reasoning",
  "components": {
    "input_layer": "Attends to input numbers and operators",
    "hidden_neurons": [
      {"layer": 7, "head": 12, "role": "tracks intermediate values"},
      {"layer": 8, "head": 3, "role": "verifies final sum against expected range"}
    ],
    "output_layer": "Predicts 'incorrect' when hidden neurons disagree"
  },
  "confidence": 0.87,
  "failure_conditions": [
    "Intermediate value overflow",
    "Skipping verification step",
    "Using incorrect algorithm"
  ]
}
```

---

### 4. Feature Interpretability Reports (`feature_interpretation/`)

#### Files Generated:
```
feature_interpretation/
├── feature_activations.csv          # Which inputs activate which features
├── semantic_clustering.json         # Grouped features by meaning
└── sparse_codebook_mapping.txt      # For SAE-based analysis
```

#### Feature Interpretation Format:
```csv
feature_id,activation_count,avg_activation,semantics,error_associated
layer_7.head_12.001,342,0.789,"Detects intermediate value mismatches",true
layer_7.head_12.045,289,0.612,"Attends to operator tokens",false
```

---

## Report Generation Pipeline

### After Training Linear Probe:
```bash
cd reports/linear_probe_reports/

# Generate summary report
python generate_linear_probe_report.py \
    --input ../activations/batch_probe.npy \
    --output probe_summary.md

# Create visualizations
python create_probe_viz.py \
    --predictions ../probes/results.json \
    --save-dir .
```

### After Circuit Discovery:
```bash
cd reports/circuit_findings/

# Document discovered circuits
python document_circuits.py \
    --circuits ../activations/discovered_circuits.json \
    --model_info ../../config/model_spec.yaml \
    --output circuit_interpretations.md
```

---

## Storage Structure Summary
```
reports/
├── linear_probe_reports/       # Probe accuracy, features
│   └── layer_N_probe_results.json
├── visualizations/             # Images/charts from analysis
│   ├── activation_pca_scatter.png
│   └── neuron_heatmaps.png
├── circuit_findings/           # Discovered circuits and their interpretations
│   └── discovered_circuits.json
└── feature_interpretation/     # Feature semantics (from SAE or probing)
    └── semantic_feature_descriptions.txt
```

---

## Key Report Metrics to Track

### Linear Probe Reports:
1. **Probe accuracy**: What % of time can we predict "correct" vs "incorrect"?
2. **Layer divergence**: At which layer do correct/incorrect paths split?
3. **Feature sparsity**: How many features matter for error detection?

### Circuit Findings:
1. **Circuit depth**: Number of layers in detected computation pathway
2. **Attention concentration**: Do circuits use focused or distributed attention?
3. **Failure triggers**: What specific conditions activate the circuit?

### Feature Interpretability:
1. **Feature saturation**: At what activation level do features "fire"?
2. **Semantic clustering**: Do related features cluster together?
3. **Error correlation**: Which features correlate with output errors?
