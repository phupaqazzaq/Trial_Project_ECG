"""Model factory: build the right model from a config dictionary."""

from src.models.cnn import CNN1D
from src.models.hybrid import HybridCNNTransformer
from src.models.transformer import PatchTransformer
from src.models.window import SlidingWindow

MODELS = {
    "cnn": CNN1D,
    "transformer": PatchTransformer,
    "hybrid": HybridCNNTransformer,
}


def build_model(config):
    """config['model'] picks the class, config['model_args'] are its keyword arguments.

    Optional config `window` (e.g. 250): wrap the model so it predicts a full ECG by
    averaging over sliding windows of that length (see src/models/window.py).
    """
    model_class = MODELS[config["model"]]
    model = model_class(**config.get("model_args", {}))
    if config.get("window"):
        model = SlidingWindow(model, config["window"], config.get("window_stride", config["window"] // 2))
    return model
