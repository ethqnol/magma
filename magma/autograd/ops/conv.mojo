from std.algorithm.functional import vectorize
from std.utils.index import IndexList
from max.algorithm import parallelize

from magma import (
    ImmTensorView,
    MutTensorView,
    TensorShape,
    accum_dtype,
    nelts_of,
)
from magma.autograd.attributes import Attribute, AttributeVector


@always_inline
def get_result_shape(
    input_shape: TensorShape,
    kernel_shape: TensorShape,
    padding: IndexList[2],
    stride: IndexList[2],
    dilation: IndexList[2],
) -> IndexList[2]:
    """Calculates the X and Y dimensions of the resulting convolution."""
    var result_x_dim = (
        (
            input_shape[-2]
            + (2 * padding[0])
            - dilation[0] * (kernel_shape[-2] - 1)
            - 1
        )
        // stride[0]
    ) + 1
    var result_y_dim = (
        (
            input_shape[-1]
            + (2 * padding[1])
            - dilation[1] * (kernel_shape[-1] - 1)
            - 1
        )
        // stride[1]
    ) + 1

    return IndexList[2](result_x_dim, result_y_dim)


struct CONV2D:
    @staticmethod
    def result_shape(
        input_shape: TensorShape,
        kernel_shape: TensorShape,
        bias_shape: TensorShape,
        attributes: AttributeVector,
    ) -> TensorShape:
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
            input_shape, kernel_shape, padding, stride, dilation
        )

        return TensorShape(input_shape[0], kernel_shape[0], res[0], res[1])

    @staticmethod
    def forward[
        dt: DType,
        //,
        input_shape: TensorShape,
        kernel_shape: TensorShape,
        bias_shape: TensorShape,
        attributes: AttributeVector,
    ](
        outputs: MutTensorView[dt, _],
        inputs: ImmTensorView[dt, _],
        kernel: ImmTensorView[dt, _],
        bias: ImmTensorView[dt, _],
    ) where dt.is_floating_point():
        """Perform 2D convolution on input tensor with kernel and bias."""
        comptime padding = attributes["padding"].or_else(
            Attribute("padding", IndexList[2](0, 0))
        ).to_static[2]()
        comptime stride = attributes["stride"].or_else(
            Attribute("stride", IndexList[2](1, 1))
        ).to_static[2]()
        comptime dilation = attributes["dilation"].or_else(
            Attribute("dilation", IndexList[2](1, 1))
        ).to_static[2]()

        comptime padding_x = padding[0]
        comptime padding_y = padding[1]
        comptime stride_x = stride[0]
        comptime stride_y = stride[1]
        comptime dilation_x = dilation[0]
        comptime dilation_y = dilation[1]

        comptime output_shape = Self.result_shape(
            input_shape, kernel_shape, bias_shape, attributes
        )

        comptime batch_size = input_shape[0]
        comptime in_channels = input_shape[1]
        comptime in_x = input_shape[2]
        comptime in_y = input_shape[3]
        comptime out_channels = kernel_shape[0]
        comptime k_x = kernel_shape[2]
        comptime k_y = kernel_shape[3]
        comptime out_x = output_shape[2]
        comptime out_y = output_shape[3]
        comptime col_x = out_x
        comptime col_y = out_y

        comptime col_shape = TensorShape(
            batch_size, col_x * col_y, in_channels * k_x * k_y
        )

        comptime inputs_strides = input_shape.strides()
        comptime kernel_strides = kernel_shape.strides()
        comptime outputs_strides = output_shape.strides()
        comptime col_strides = col_shape.strides()
        comptime acc_dt = accum_dtype[dt]()
        comptime width = nelts_of[dt]()

        var col = List[Scalar[dt]](
            length=col_shape.num_elements(), fill=Scalar[dt](0)
        )
        var col_ptr = col.unsafe_ptr()
        var inputs_ptr = inputs.data()
        var kernel_ptr = kernel.data()
        var bias_ptr = bias.data()
        var outputs_ptr = outputs.data()

        def im2col(batch: Int) {imm col_ptr, imm inputs_ptr}:
            for ux in range(out_x):
                for uy in range(out_y):
                    for in_ch in range(in_channels):
                        for kx in range(k_x):
                            for ky in range(k_y):
                                var ix = (
                                    ux * stride_x - padding_x + kx * dilation_x
                                )
                                var iy = (
                                    uy * stride_y - padding_y + ky * dilation_y
                                )

                                if ix < 0 or iy < 0 or ix >= in_x or iy >= in_y:
                                    continue

                                var col_index = (
                                    batch * col_strides[0]
                                    + (ux * col_y + uy) * col_strides[1]
                                    + (in_ch * k_x * k_y + kx * k_y + ky)
                                )

                                var input_index = (
                                    batch * inputs_strides[0]
                                    + in_ch * inputs_strides[1]
                                    + ix * inputs_strides[2]
                                    + iy
                                )

                                col_ptr[unsafe_offset=col_index] = inputs_ptr[
                                    unsafe_offset=input_index
                                ]

        parallelize(im2col, batch_size)

        def conv(
            batch: Int,
        ) {imm col_ptr, imm kernel_ptr, imm bias_ptr, imm outputs_ptr}:
            for out_ch in range(out_channels):
                for ux in range(out_x):
                    for uy in range(out_y):
                        var result = SIMD[acc_dt, width](0)

                        def v_im2col[
                            _nelts: Int
                        ](in_ch_kx_ky: Int) {
                            mut result,
                            imm col_ptr,
                            imm kernel_ptr,
                            imm batch,
                            imm ux,
                            imm uy,
                            imm out_ch,
                        }:
                            var col_index = (
                                batch * col_strides[0]
                                + (ux * col_y + uy) * col_strides[1]
                                + in_ch_kx_ky
                            )

                            var kernel_index = (
                                out_ch * kernel_strides[0] + in_ch_kx_ky
                            )

                            comptime if _nelts == width:
                                result += (
                                    col_ptr.unsafe_load[width=width](
                                        col_index
                                    ).cast[acc_dt]()
                                    * kernel_ptr.unsafe_load[width=width](
                                        kernel_index
                                    ).cast[acc_dt]()
                                )
                            else:
                                result[0] += (
                                    col_ptr.unsafe_load[width=_nelts](
                                        col_index
                                    ).cast[acc_dt]()
                                    * kernel_ptr.unsafe_load[width=_nelts](
                                        kernel_index
                                    ).cast[acc_dt]()
                                ).reduce_add()

                        vectorize[width](in_channels * k_x * k_y, v_im2col)

                        var output_index = (
                            batch * outputs_strides[0]
                            + out_ch * outputs_strides[1]
                            + ux * outputs_strides[2]
                            + uy
                        )

                        outputs_ptr[unsafe_offset=output_index] = (
                            result.reduce_add()
                            + bias_ptr[unsafe_offset=out_ch].cast[acc_dt]()
                        ).cast[dt]()

        parallelize(conv, batch_size)
        _ = col^

    @staticmethod
    def backward[
        dt: DType,
        //,
        tensor_id: Int,
        ug_shape: TensorShape,
        input_shape: TensorShape,
        kernel_shape: TensorShape,
        bias_shape: TensorShape,
        attributes: AttributeVector,
    ](
        ug: ImmTensorView[dt, _],
        inputs: ImmTensorView[dt, _],
        kernel: ImmTensorView[dt, _],
        bias: ImmTensorView[dt, _],
        grad: MutTensorView[dt, _],
    ) where dt.is_floating_point():
        """Backward operation of 2D convolution."""
        comptime padding = attributes["padding"].or_else(
            Attribute("padding", IndexList[2](0, 0))
        ).to_static[2]()
        comptime stride = attributes["stride"].or_else(
            Attribute("stride", IndexList[2](1, 1))
        ).to_static[2]()
        comptime dilation = attributes["dilation"].or_else(
            Attribute("dilation", IndexList[2](1, 1))
        ).to_static[2]()
        comptime padding_0 = padding[0]
        comptime padding_1 = padding[1]
        comptime stride_0 = stride[0]
        comptime stride_1 = stride[1]
        comptime dilation_0 = dilation[0]
        comptime dilation_1 = dilation[1]

        comptime inputs_strides = input_shape.strides()
        comptime kernel_strides = kernel_shape.strides()
        comptime ug_strides = ug_shape.strides()
        comptime inputs_strides_0 = inputs_strides[0]
        comptime inputs_strides_1 = inputs_strides[1]
        comptime inputs_strides_2 = inputs_strides[2]
        comptime kernel_strides_0 = kernel_strides[0]
        comptime kernel_strides_1 = kernel_strides[1]
        comptime kernel_strides_2 = kernel_strides[2]
        comptime ug_strides_0 = ug_strides[0]
        comptime ug_strides_1 = ug_strides[1]
        comptime ug_strides_2 = ug_strides[2]

        comptime input_shape_0 = input_shape[0]
        comptime input_shape_1 = input_shape[1]
        comptime input_shape_2 = input_shape[2]
        comptime input_shape_3 = input_shape[3]
        comptime kernel_shape_2 = kernel_shape[2]
        comptime kernel_shape_3 = kernel_shape[3]
        comptime ug_shape_0 = ug_shape[0]
        comptime ug_shape_1 = ug_shape[1]
        comptime ug_shape_2 = ug_shape[2]
        comptime ug_shape_3 = ug_shape[3]

        comptime acc_dt = accum_dtype[dt]()
        var res_ptr = grad.data()
        var ug_ptr = ug.data()

        comptime if tensor_id == 0:
            var kernel_ptr = kernel.data()

            def input_grad(
                batch: Int,
            ) {imm res_ptr, imm ug_ptr, imm kernel_ptr}:
                for out_ch in range(ug_shape_1):
                    for ux in range(ug_shape_2):
                        for uy in range(ug_shape_3):
                            var ix_base = ux * stride_0 - padding_0
                            var iy_base = uy * stride_1 - padding_1

                            var ug_val = ug_ptr[
                                unsafe_offset=batch * ug_strides_0
                                + out_ch * ug_strides_1
                                + ux * ug_strides_2
                                + uy
                            ]

                            for in_ch in range(input_shape_1):
                                for kx in range(kernel_shape_2):
                                    for ky in range(kernel_shape_3):
                                        var ix = ix_base + kx * dilation_0
                                        var iy = iy_base + ky * dilation_1

                                        if (
                                            ix < 0
                                            or iy < 0
                                            or ix >= input_shape_2
                                            or iy >= input_shape_3
                                        ):
                                            continue

                                        var kernel_index = (
                                            out_ch * kernel_strides_0
                                            + in_ch * kernel_strides_1
                                            + kx * kernel_strides_2
                                            + ky
                                        )

                                        var input_index = (
                                            batch * inputs_strides_0
                                            + in_ch * inputs_strides_1
                                            + ix * inputs_strides_2
                                            + iy
                                        )
                                        res_ptr[unsafe_offset=input_index] += (
                                            kernel_ptr[
                                                unsafe_offset=kernel_index
                                            ]
                                            * ug_val
                                        )

            parallelize(input_grad, input_shape_0)

        elif tensor_id == 1:
            var inputs_ptr = inputs.data()

            def kernel_grad(
                out_ch: Int,
            ) {imm res_ptr, imm inputs_ptr, imm ug_ptr}:
                var channel_offset = out_ch * kernel_strides_0
                for k in range(input_shape_1 * kernel_shape_2 * kernel_shape_3):
                    var div_res, ky = divmod(k, kernel_shape_3)
                    var in_ch = k // (kernel_shape_2 * kernel_shape_3)
                    var kx = div_res % kernel_shape_2

                    var result = Scalar[acc_dt](0)
                    for batch in range(input_shape_0):
                        for ux in range(ug_shape_2):
                            for uy in range(ug_shape_3):
                                var ix = (
                                    ux * stride_0 - padding_0 + kx * dilation_0
                                )
                                var iy = (
                                    uy * stride_1 - padding_1 + ky * dilation_1
                                )

                                if (
                                    ix < 0
                                    or iy < 0
                                    or ix >= input_shape_2
                                    or iy >= input_shape_3
                                ):
                                    continue

                                var input_index = (
                                    batch * inputs_strides_0
                                    + in_ch * inputs_strides_1
                                    + ix * inputs_strides_2
                                    + iy
                                )
                                var ug_index = (
                                    batch * ug_strides_0
                                    + out_ch * ug_strides_1
                                    + ux * ug_strides_2
                                    + uy
                                )

                                result += (
                                    inputs_ptr[unsafe_offset=input_index].cast[
                                        acc_dt
                                    ]()
                                    * ug_ptr[unsafe_offset=ug_index].cast[
                                        acc_dt
                                    ]()
                                )

                    var kernel_index = channel_offset + k
                    res_ptr[unsafe_offset=kernel_index] += result.cast[dt]()

            parallelize(kernel_grad, ug_shape_1)

        else:

            def bias_grad(out_ch: Int) {imm res_ptr, imm ug_ptr}:
                var channel_offset = out_ch * ug_strides_1
                var sum = Scalar[acc_dt](0)
                for batch in range(ug_shape_0):
                    var batch_offset = batch * ug_strides_0 + channel_offset

                    def vec_sum[
                        w: Int
                    ](ux_uy: Int) {mut sum, imm ug_ptr, imm batch_offset}:
                        sum += (
                            ug_ptr.unsafe_load[width=w](batch_offset + ux_uy)
                            .cast[acc_dt]()
                            .reduce_add()
                        )

                    vectorize[nelts_of[dt]()](ug_shape_2 * ug_shape_3, vec_sum)

                res_ptr[unsafe_offset=out_ch] += sum.cast[dt]()

            parallelize(bias_grad, ug_shape_1)
