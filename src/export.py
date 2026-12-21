"""Trained models to ONNX, and the neural networks to INT8. Every ONNX file takes a float32
array of (batch, 10, features) for networks or (batch, 10 * features) for trees."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_dynamic, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

OPSET = 17


def session(path, threads=1):
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def probabilities(sess, X):
    """Class probabilities as an array, whatever the converter named its outputs."""
    out = sess.run([sess.get_outputs()[-1].name], {sess.get_inputs()[0].name: X})[0]
    return np.asarray(out, np.float32)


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
