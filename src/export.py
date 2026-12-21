"""Trained models to ONNX, and the neural networks to INT8. Every ONNX file takes a float32
array of (batch, 10, features) for networks or (batch, 10 * features) for trees."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_dynamic, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.runtime import probabilities, session

OPSET = 17


def net_to_onnx(model, path, window, n_features):
    import tensorflow as tf
    import tf2onnx
    fn = tf.function(lambda x: model(x, training=False),
                     input_signature=[tf.TensorSpec([None, window, n_features], tf.float32, name="x")])
    proto, _ = tf2onnx.convert.from_function(fn, input_signature=fn.input_signature, opset=OPSET)
    # tf2onnx leaves the Transformer's fixed position table as a second input; store it in the file
    for extra in [i for i in proto.graph.input if i.name != "x"]:
        from src.paper_code.nets import positional_encoding
        d_model = extra.type.tensor_type.shape.dim[2].dim_value
        table = positional_encoding(window, d_model).numpy()
        proto.graph.initializer.append(onnx.numpy_helper.from_array(table, extra.name))
        proto.graph.input.remove(extra)
    onnx.save(proto, str(path))


def tree_to_onnx(model, kind, path, n_inputs):
    if kind in ("RandomForest", "DecisionTree"):
        from skl2onnx import to_onnx
        proto = to_onnx(model, np.zeros((1, n_inputs), np.float32), target_opset=OPSET,
                        options={id(model): {"zipmap": False}})
    else:
        import onnxmltools
        from onnxmltools.convert.common.data_types import FloatTensorType
        convert = onnxmltools.convert_xgboost if kind == "XGBoost" else onnxmltools.convert_lightgbm
        extra = {} if kind == "XGBoost" else {"zipmap": False}
        proto = convert(model, initial_types=[("x", FloatTensorType([None, n_inputs]))], target_opset=15, **extra)
    onnx.save(proto, str(path))


class Calibration(CalibrationDataReader):
    def __init__(self, X, name, batch=100):
        self.batches = iter([{name: X[i:i + batch]} for i in range(0, len(X), batch)])

    def get_next(self):
        return next(self.batches, None)


def to_int8(kind, fp32, int8, X_calibration):
    """CNN: static INT8, calibrated on training windows. LSTM and Transformer: dynamic INT8.
    This is ONNX Runtime's own advice for the two families."""
    ready = str(int8) + ".prep"
    quant_pre_process(str(fp32), ready, skip_symbolic_shape=True)
    if kind == "CNN":
        name = onnx.load(ready).graph.input[0].name
        quantize_static(ready, str(int8), Calibration(X_calibration, name), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax)
    else:
        quantize_dynamic(ready, str(int8), weight_type=QuantType.QInt8, per_channel=True)
    os.remove(ready)


def main():
    """Export every trained model and check it against the original on the test set."""
    import json
    import pickle

    from src.config import DATA, MODELS, NETS, RESULTS, SEED, TREES, WINDOW
    from src.train import load
    Z, _ = load("test")
    train, _ = load("train")
    calibration = train[np.random.default_rng(SEED).choice(len(train), 500, replace=False)]
    path = RESULTS / "export.json"
    report = json.load(open(path)) if path.exists() else {}
    for name in NETS + TREES:
        out = MODELS / f"{name}_fp32.onnx"
        if name in NETS:
            import tensorflow as tf
            model = tf.keras.models.load_model(MODELS / "native" / f"{name}.keras", compile=False)
            net_to_onnx(model, out, WINDOW, Z.shape[2])
            to_int8(name, out, MODELS / f"{name}_int8.onnx", calibration)
            X, original = Z, model.predict(Z, batch_size=512, verbose=0)
        else:
            out = MODELS / "native" / f"{name}.onnx"      # too large or not needed by the service
            model = pickle.load(open(MODELS / "native" / f"{name}.pkl", "rb"))
            X = Z.reshape(len(Z), -1)
            tree_to_onnx(model, name, out, X.shape[1])
            original = model.predict_proba(X)
        s = session(out, threads=0)
        got = np.concatenate([probabilities(s, X[i:i + 1000]) for i in range(0, len(X), 1000)])
        report[name] = {"largest_probability_difference": float(np.abs(got - original).max()),
                        "same_class": float((got.argmax(1) == original.argmax(1)).mean()),
                        "onnx_kb": round(out.stat().st_size / 1024)}
        if name in NETS:
            report[name]["int8_kb"] = round((MODELS / f"{name}_int8.onnx").stat().st_size / 1024)
        report[name]["passed"] = report[name]["largest_probability_difference"] < 0.001
        json.dump(report, open(path, "w"), indent=2)
        print(name, report[name], flush=True)


if __name__ == "__main__":
    main()
