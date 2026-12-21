"""Loading and running an ONNX file. Kept apart from src/export.py so the service needs no training packages."""
import numpy as np
import onnxruntime as ort


def session(path, threads=1):
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def probabilities(sess, X):
    """Class probabilities as an array, whatever the converter named its outputs."""
    out = sess.run([sess.get_outputs()[-1].name], {sess.get_inputs()[0].name: X})[0]
    return np.asarray(out, np.float32)
