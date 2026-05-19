# analysis/xai_algos/base_explainer.py
from abc import ABC, abstractmethod


class BaseExplainer(ABC):
    def __init__(self, model, data_context, is_classifier, is_nn, pred_val=0):
        self.model = model
        self.data_context = data_context
        self.is_classifier = is_classifier
        self.is_nn = is_nn
        self.pred_val = pred_val
        self.feature_names = data_context.get("feature_names", [])

    @abstractmethod
    def explain(self, output_dir, report_id) -> dict:
        """Returns a dict with 'narrative' (str) and optional 'plots' (dict of paths)."""
        pass
