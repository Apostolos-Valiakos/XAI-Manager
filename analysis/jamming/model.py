# analysis/jamming/model.py
import numpy as np

from .preprocessing import ALL_INPUTS


class OnnxJammingModel:
    """Thin batched wrapper around an onnxruntime session for the jamming CNN."""

    def __init__(self, model_path: str, batch_size: int = 256):
        import onnxruntime as ort

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.batch_size = batch_size
        names = {i.name for i in self.session.get_inputs()}
        missing = [n for n in ALL_INPUTS if n not in names]
        if missing:
            raise ValueError(
                "ONNX model does not look like the jamming CNN — missing inputs: "
                + ", ".join(missing)
            )

    def predict_proba(self, inputs: dict) -> np.ndarray:
        """inputs: dict of normalised arrays sharing the batch dimension -> [N, C] probs."""
        n = inputs[ALL_INPUTS[0]].shape[0]
        out = []
        for s in range(0, n, self.batch_size):
            # ascontiguousarray: callers may pass broadcast views (e.g. one grid
            # repeated across SHAP coalitions) to avoid materialising huge copies.
            batch = {
                k: np.ascontiguousarray(inputs[k][s:s + self.batch_size], dtype=np.float32)
                for k in ALL_INPUTS
            }
            out.append(self.session.run(None, batch)[0])
        return np.concatenate(out, axis=0)


def inspect_onnx(path: str) -> dict:
    """Describe an ONNX model's I/O signature (for the Model Library inspection panel)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    fmt = lambda nodes: [
        {"name": n.name, "shape": [d if isinstance(d, int) else "N" for d in n.shape], "type": n.type}
        for n in nodes
    ]
    return {"inputs": fmt(sess.get_inputs()), "outputs": fmt(sess.get_outputs())}
