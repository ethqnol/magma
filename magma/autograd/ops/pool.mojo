from max.algorithm import parallelize
from std.math import max, min
from std.utils.index import IndexList
from std.utils.numerics import min_or_neg_inf

from magma import (
    ImmTensorView,
    MutTensorView,
    PARALLEL_ELEM_THRESHOLD,
    TensorShape,
    accum_dtype,
)
from magma.autograd.attributes import Attribute, AttributeVector
from magma.autograd.ops.conv import get_result_shape


struct MAXPOOL2D:
    @staticmethod
    def result_shape(
        input_shape: TensorShape, attributes: AttributeVector
    ) -> TensorShape:
        var kernel_size = (
            attributes["kernel_size"]
            .or_else(Attribute("kernel_size", IndexList[2](2, 2)))
            .to_static[2]()
        )
        var padding = (
            attributes["padding"]
            .or_else(Attribute("padding", IndexList[2](0, 0)))
            .to_static[2]()
        )
        var stride = (
            attributes["stride"]
            .or_else(Attribute("stride", IndexList[2](1, 1)))
            .to_static[2]()
        )
        var dilation = (
            attributes["dilation"]
            .or_else(Attribute("dilation", IndexList[2](1, 1)))
            .to_static[2]()
        )

        var res = get_result_shape(
            input_shape,
            TensorShape(kernel_size[0], kernel_size[1]),
            padding,
            stride,
            dilation,
        )

        return TensorShape(input_shape[0], input_shape[1], res[0], res[1])

    @staticmethod
    def forward[
        dt: DType, //, input_shape: TensorShape, attributes: AttributeVector
    ](outputs: MutTensorView[dt, _], inputs: ImmTensorView[dt, _]):
        """Returns the max value of each kernel in the input tensor."""
        comptime kernel_size = attributes["kernel_size"].or_else(
            Attribute("kernel_size", IndexList[2](2, 2))
        ).to_static[2]()
        comptime padding = attributes["padding"].or_else(
            Attribute("padding", IndexList[2](0, 0))
        ).to_static[2]()
        comptime stride = attributes["stride"].or_else(
            Attribute("stride", IndexList[2](1, 1))
        ).to_static[2]()
        comptime dilation = attributes["dilation"].or_else(
            Attribute("dilation", IndexList[2](1, 1))
        ).to_static[2]()

        comptime inputs_strides = input_shape.strides()
        comptime output_shape = Self.result_shape(input_shape, attributes)
        comptime outputs_strides = output_shape.strides()

        for batch in range(input_shape[0]):
            for in_ch in range(input_shape[1]):
                for x in range(output_shape[2]):
                    for y in range(output_shape[3]):
                        var max_val: Scalar[dt] = min_or_neg_inf[dt]()
                        var ix_base = x * stride[0] - padding[0]
                        var iy_base = y * stride[1] - padding[1]
                        for kx in range(kernel_size[0]):
                            for ky in range(kernel_size[1]):
                                var ix = ix_base + kx * dilation[0]
                                var iy = iy_base + ky * dilation[1]

                                if (
                                    ix < 0
                                    or iy < 0
                                    or ix >= input_shape[2]
                                    or iy >= input_shape[3]
                                ):
                                    continue

                                var idx = (
                                    batch * inputs_strides[0]
                                    + in_ch * inputs_strides[1]
                                    + ix * inputs_strides[2]
                                    + iy
                                )

                                var val = inputs[idx]
                                if val > max_val:
                                    max_val = val

                        var out_idx = (
                            batch * outputs_strides[0]
                            + in_ch * outputs_strides[1]
                            + x * outputs_strides[2]
                            + y
                        )

                        outputs[out_idx] = max_val

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        input_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        inputs: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ):
        """Backward operation of MAXPOOL2D."""
        comptime kernel_size = attributes["kernel_size"].or_else(
            Attribute("kernel_size", IndexList[2](2, 2))
        ).to_static[2]()
        comptime padding = attributes["padding"].or_else(
            Attribute("padding", IndexList[2](0, 0))
        ).to_static[2]()
        comptime stride = attributes["stride"].or_else(
            Attribute("stride", IndexList[2](1, 1))
        ).to_static[2]()
        comptime dilation = attributes["dilation"].or_else(
            Attribute("dilation", IndexList[2](1, 1))
        ).to_static[2]()

        comptime ug_strides = ug_shape.strides()
        comptime inputs_strides = input_shape.strides()

        for batch in range(input_shape[0]):
            for in_ch in range(input_shape[1]):
                for x in range(ug_shape[2]):
                    for y in range(ug_shape[3]):
                        var max_val: Scalar[dt] = min_or_neg_inf[dt]()
                        var max_idx: Int = -1
                        var ix_base = x * stride[0] - padding[0]
                        var iy_base = y * stride[1] - padding[1]
                        for kx in range(kernel_size[0]):
                            for ky in range(kernel_size[1]):
                                var ix = ix_base + kx * dilation[0]
                                var iy = iy_base + ky * dilation[1]

                                if (
                                    ix < 0
                                    or iy < 0
                                    or ix >= input_shape[2]
                                    or iy >= input_shape[3]
                                ):
                                    continue

                                var idx = (
                                    batch * inputs_strides[0]
                                    + in_ch * inputs_strides[1]
                                    + ix * inputs_strides[2]
                                    + iy
                                )

                                var val = inputs[idx]
                                if val > max_val:
                                    max_val = val
                                    max_idx = idx

                        var ug_idx = (
                            batch * ug_strides[0]
                            + in_ch * ug_strides[1]
                            + x * ug_strides[2]
                            + y
                        )

                        if max_idx >= 0:
                            grad[max_idx] += ug[ug_idx]


struct AVGPOOL2D:
    """2D average pooling operator over NCHW tensors."""

    @staticmethod
    def result_shape(
        input_shape: TensorShape, attributes: AttributeVector
    ) -> TensorShape:
        var kernel_size = (
            attributes["kernel_size"]
            .or_else(Attribute("kernel_size", IndexList[2](2, 2)))
            .to_static[2]()
        )
        var padding = (
            attributes["padding"]
            .or_else(Attribute("padding", IndexList[2](0, 0)))
            .to_static[2]()
        )
        var stride = (
            attributes["stride"]
            .or_else(Attribute("stride", kernel_size))
            .to_static[2]()
        )

        var res = get_result_shape(
            input_shape,
            TensorShape(kernel_size[0], kernel_size[1]),
            padding,
            stride,
            IndexList[2](1, 1),
        )
        return TensorShape(input_shape[0], input_shape[1], res[0], res[1])

    @staticmethod
    def forward[
        dt: DType, //, input_shape: TensorShape, attributes: AttributeVector
    ](
        outputs: MutTensorView[dt, _], inputs: ImmTensorView[dt, _]
    ) where dt.is_floating_point():
        """Compute average value over each 2D pooling window."""
        comptime kernel_size = attributes["kernel_size"].or_else(
            Attribute("kernel_size", IndexList[2](2, 2))
        ).to_static[2]()
        comptime padding = attributes["padding"].or_else(
            Attribute("padding", IndexList[2](0, 0))
        ).to_static[2]()
        comptime stride = attributes["stride"].or_else(
            Attribute("stride", kernel_size)
        ).to_static[2]()
        comptime include_pad = attributes["include_pad"].or_else(
            Attribute("include_pad", 1)
        ).to_int() != 0
        comptime output_shape = Self.result_shape(input_shape, attributes)
        comptime N = input_shape[0]
        comptime C = input_shape[1]
        comptime in_h = input_shape[2]
        comptime in_w = input_shape[3]
        comptime out_h = output_shape[2]
        comptime out_w = output_shape[3]
        comptime k_h = kernel_size[0]
        comptime k_w = kernel_size[1]
        comptime p_h = padding[0]
        comptime p_w = padding[1]
        comptime s_h = stride[0]
        comptime s_w = stride[1]
        comptime in_plane = in_h * in_w
        comptime out_plane = out_h * out_w
        comptime acc_dt = accum_dtype[dt]()

        comptime if acc_dt.is_floating_point():
            var in_ptr = inputs.data()
            var out_ptr = outputs.data()

            def pool_nc(nc: Int) {imm in_ptr, imm out_ptr}:
                var in_base = nc * in_plane
                var out_base = nc * out_plane
                for oh in range(out_h):
                    var h_raw = oh * s_h - p_h
                    var h_start = max(0, h_raw)
                    var h_end = min(in_h, h_raw + k_h)
                    for ow in range(out_w):
                        var w_raw = ow * s_w - p_w
                        var w_start = max(0, w_raw)
                        var w_end = min(in_w, w_raw + k_w)
                        var acc = Scalar[acc_dt](0.0)
                        for ih in range(h_start, h_end):
                            var row = in_base + ih * in_w
                            for iw in range(w_start, w_end):
                                acc += in_ptr[unsafe_offset=row + iw].cast[
                                    acc_dt
                                ]()
                        var divisor = (k_h * k_w) if include_pad else (
                            h_end - h_start
                        ) * (w_end - w_start)
                        var val = (
                            acc / Scalar[acc_dt](divisor)
                        ) if divisor > 0 else Scalar[acc_dt](0.0)
                        out_ptr.unsafe_store(
                            out_base + oh * out_w + ow, val.cast[dt]()
                        )

            comptime if (
                N * C * out_plane >= PARALLEL_ELEM_THRESHOLD and N * C >= 2
            ):
                parallelize(pool_nc, N * C)
            else:
                for nc in range(N * C):
                    pool_nc(nc)

    @staticmethod
    def backward[
        dt: DType,
        //,
        ug_shape: TensorShape,
        input_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        inputs: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward pass of AVGPOOL2D."""
        comptime kernel_size = attributes["kernel_size"].or_else(
            Attribute("kernel_size", IndexList[2](2, 2))
        ).to_static[2]()
        comptime padding = attributes["padding"].or_else(
            Attribute("padding", IndexList[2](0, 0))
        ).to_static[2]()
        comptime stride = attributes["stride"].or_else(
            Attribute("stride", kernel_size)
        ).to_static[2]()
        comptime include_pad = attributes["include_pad"].or_else(
            Attribute("include_pad", 1)
        ).to_int() != 0
        comptime N = input_shape[0]
        comptime C = input_shape[1]
        comptime in_h = input_shape[2]
        comptime in_w = input_shape[3]
        comptime out_h = ug_shape[2]
        comptime out_w = ug_shape[3]
        comptime k_h = kernel_size[0]
        comptime k_w = kernel_size[1]
        comptime p_h = padding[0]
        comptime p_w = padding[1]
        comptime s_h = stride[0]
        comptime s_w = stride[1]
        comptime in_plane = in_h * in_w
        comptime out_plane = out_h * out_w
        comptime acc_dt = accum_dtype[dt]()

        comptime if acc_dt.is_floating_point():
            var ug_ptr = ug.data()
            var g_ptr = grad.data()

            def bw_nc(nc: Int) {imm ug_ptr, imm g_ptr}:
                var g_base = nc * in_plane
                var ug_base = nc * out_plane
                for oh in range(out_h):
                    var h_raw = oh * s_h - p_h
                    var h_start = max(0, h_raw)
                    var h_end = min(in_h, h_raw + k_h)
                    for ow in range(out_w):
                        var w_raw = ow * s_w - p_w
                        var w_start = max(0, w_raw)
                        var w_end = min(in_w, w_raw + k_w)
                        var divisor = (k_h * k_w) if include_pad else (
                            h_end - h_start
                        ) * (w_end - w_start)
                        if divisor <= 0:
                            continue
                        var contrib = ug_ptr[
                            unsafe_offset=ug_base + oh * out_w + ow
                        ].cast[acc_dt]() / Scalar[acc_dt](divisor)
                        for ih in range(h_start, h_end):
                            var row = g_base + ih * in_w
                            for iw in range(w_start, w_end):
                                var idx = row + iw
                                g_ptr.unsafe_store(
                                    idx,
                                    (
                                        g_ptr[unsafe_offset=idx].cast[acc_dt]()
                                        + contrib
                                    ).cast[dt](),
                                )

            comptime if (
                N * C * out_plane >= PARALLEL_ELEM_THRESHOLD and N * C >= 2
            ):
                parallelize(bw_nc, N * C)
            else:
                for nc in range(N * C):
                    bw_nc(nc)
