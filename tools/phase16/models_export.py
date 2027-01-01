"""Export the small Phase 16 training networks as standard INT8 TFLite files.

This encoder only uses the published TFLite schema. It has no dependencies on
the scheduler, its operator implementations or its output reference.
"""
import flatbuffers
import numpy as np
import tflite as tf


class Encoder:
    def __init__(self):
        self.builder = flatbuffers.Builder(8192)
        self.buffers = [self.table("Buffer")]
        self.tensors = []
        self.codes = {}
        self.ops = []

    def table(self, kind, **fields):
        b = self.builder
        getattr(tf, kind + "Start")(b)
        for key, value in fields.items():
            getattr(tf, kind + "Add" + key)(b, value)
        return getattr(tf, kind + "End")(b)

    def vector(self, values, dtype="<i4"):
        return self.builder.CreateNumpyVector(np.atleast_1d(np.asarray(values, dtype)))

    def offsets(self, entries):
        self.builder.StartVector(4, len(entries), 4)
        for offset in reversed(entries):
            self.builder.PrependUOffsetTRelative(offset)
        return self.builder.EndVector()

    def tensor(self, name, shape, scale=None, zero=0, *, axis=0, data=None):
        index, code, attrs = 0, tf.TensorType.INT8, {}
        if data is not None:
            index = len(self.buffers)
            self.buffers.append(self.table("Buffer", Data=self.builder.CreateByteVector(data.tobytes())))
            if data.dtype == np.int32:
                code = tf.TensorType.INT32
        if scale is not None:
            zeros = np.broadcast_to(zero, (np.size(scale),)).copy()
            attrs["Quantization"] = self.table(
                "QuantizationParameters", Scale=self.vector(scale, "<f4"),
                ZeroPoint=self.vector(zeros, "<i8"), QuantizedDimension=axis)
        self.tensors.append(self.table("Tensor", Shape=self.vector(shape), Type=code, Buffer=index,
                                       Name=self.builder.CreateString(name), **attrs))
        return len(self.tensors) - 1

    def add(self, kind, version, inputs, output, options, **fields):
        code = getattr(tf.BuiltinOperator, kind)
        if code not in self.codes:
            self.codes[code] = self.table("OperatorCode", BuiltinCode=code,
                                          DeprecatedBuiltinCode=code, Version=version)
        self.ops.append(self.table(
            "Operator", OpcodeIndex=list(self.codes).index(code),
            Inputs=self.vector(inputs), Outputs=self.vector([output]),
            BuiltinOptionsType=getattr(tf.BuiltinOptions, options),
            BuiltinOptions=self.table(options, **fields)))

    def finish(self):
        graph = self.table("SubGraph", Tensors=self.offsets(self.tensors), Inputs=self.vector([0]),
                           Outputs=self.vector([len(self.tensors) - 1]), Operators=self.offsets(self.ops),
                           Name=self.builder.CreateString("classifier"))
        model = self.table("Model", Version=3, OperatorCodes=self.offsets(list(self.codes.values())),
                           Subgraphs=self.offsets([graph]), Buffers=self.offsets(self.buffers))
        self.builder.Finish(model, file_identifier=b"TFL3")
        return bytes(self.builder.Output())


def _weights(enc, prefix, scale, w, bias, depthwise=False):
    # Per-channel convolution scales. Keep the FC scale per tensor to support v4.
    flat = w.reshape(len(w), -1)
    limit = np.abs(flat).max(axis=1 if w.ndim == 4 else None)
    ws = np.maximum(limit / 127, 1e-7).astype(np.float32)
    bs = ws * np.float32(scale)
    weights = np.rint(flat / ws.reshape(-1, 1)).clip(-127, 127).astype("i1").reshape(w.shape)
    if w.ndim == 4:
        weights = weights.transpose(1, 2, 3, 0) if depthwise else weights.transpose(0, 2, 3, 1)
    biases = np.rint(bias / bs)
    if np.max(np.abs(biases)) >= 2**31:
        raise ValueError("bias overflow")
    wi = enc.tensor(prefix + "/weight", weights.shape, ws, axis=3 if depthwise else 0, data=weights)
    bi = enc.tensor(prefix + "/bias", biases.shape, bs, data=biases.astype("<i4"))
    return wi, bi


def export(shape, iq, layers, head):
    """Encode stride-one ReLU convolutions and a global average classifier."""
    h, w, c = shape
    enc = Encoder()
    scale, zp = iq
    src = enc.tensor("input", (1, h, w, c), scale, zp)
    for i, (weight, bias, depthwise, high) in enumerate(layers):
        name = f"layer{i}"
        wi, bi = _weights(enc, name, scale, weight, bias, depthwise)
        scale, zp, c = np.float32(high / 255), -128, len(weight)
        out = enc.tensor(name, (1, h, w, c), scale, zp)
        opts = dict(Padding=tf.Padding.SAME, StrideH=1, StrideW=1,
                    FusedActivationFunction=tf.ActivationFunctionType.RELU,
                    DilationHFactor=1, DilationWFactor=1)
        if depthwise:
            enc.add("DEPTHWISE_CONV_2D", 3, [src, wi, bi], out, "DepthwiseConv2DOptions",
                    DepthMultiplier=1, **opts)
        else:
            enc.add("CONV_2D", 3, [src, wi, bi], out, "Conv2DOptions", **opts)
        src = out
    pool = enc.tensor("pool", (1, 1, 1, c), scale, zp)
    enc.add("AVERAGE_POOL_2D", 2, [src], pool, "Pool2DOptions", Padding=tf.Padding.VALID,
            StrideH=1, StrideW=1, FilterHeight=h, FilterWidth=w)
    shape_id = enc.tensor("shape", (2,), data=np.array([1, c], "<i4"))
    features = enc.tensor("features", (1, c), scale, zp)
    enc.add("RESHAPE", 1, [pool, shape_id], features, "ReshapeOptions", NewShape=enc.vector([1, c]))
    weight, bias, high = head
    wi, bi = _weights(enc, "classifier", scale, weight, bias)
    logits = enc.tensor("logits", (1, len(weight)), high / 127)
    enc.add("FULLY_CONNECTED", 4, [features, wi, bi], logits, "FullyConnectedOptions")
    out = enc.tensor("probabilities", (1, len(weight)), 1 / 256, -128)
    enc.add("SOFTMAX", 2, [logits], out, "SoftmaxOptions", Beta=1.)
    return enc.finish()
