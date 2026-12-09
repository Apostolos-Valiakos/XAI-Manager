# analysis/jamming/
"""
5G NR jamming-classification pipeline (multi-input CNN exported to ONNX).

The model takes a resource grid [N, 14 symbols, 288 subcarriers, I/Q] plus
eight hand-crafted scalar features (comb-hole SNR, four log-energies, three
dispersion measures) and outputs softmax probabilities over the jamming
classes stored in a paired normalisation .npz.

It does not fit the tabular SHAP/LIME pipeline in xai_algos/ (multi-input,
image-shaped, and batch-oriented), so it has its own explainers here:
KernelSHAP over the 8 scalar features, an occlusion heatmap over the grid,
and batch-level class distribution / confusion matrix.
"""
