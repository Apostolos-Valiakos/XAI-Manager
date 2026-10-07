# analysis/code_vuln/
"""
Code-vulnerability prediction pipeline (CodeBERT + k-NN over historical CVE fixes).

Unlike the rest of the XAI Manager's tabular models, this model type takes raw
source code as input and has no scikit-learn-style .predict(). Its "explanation"
is the nearest-neighbor evidence itself (similar historical vulnerability fixes),
so it does not go through the SHAP/LIME pipeline in xai_algos/.
"""
