from max.algorithm import parallelize
from std.algorithm.functional import vectorize
from std.math import max, min
from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.os import abort
from std.utils.index import IndexList

from magma import (
    ImmTensorView,
    MutTensorView,
    PARALLEL_ELEM_THRESHOLD,
    PARALLEL_GEMM_FLOPS,
    TensorShape,
    accum_dtype,
    nelts_of,
)
from magma.autograd.attributes import Attribute, AttributeVector

from .matmul import dot_2d, dot_2d_transpose_t1, dot_2d_transpose_t2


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


@always_inline
def _im2col_batch[
    dt: DType,
    in_c: Int,
    in_x: Int,
    in_y: Int,
    k_x: Int,
    k_y: Int,
    out_x: Int,
    out_y: Int,
    pad_x: Int,
    pad_y: Int,
    stride_x: Int,
    stride_y: Int,
    dil_x: Int,
    dil_y: Int,
](col_ptr: MutPointer[Scalar[dt], _], in_ptr: ImmPointer[Scalar[dt], _],):
    """Unfold one `(C_in, H, W)` image slice into `(C_in * kH * kW, S_out)`."""
    comptime k_col = in_c * k_x * k_y
    comptime s_out = out_x * out_y
    comptime in_ch_stride = in_x * in_y

    for ch in range(in_c):
        var in_ch_base = ch * in_ch_stride
        var col_ch_base = ch * (k_x * k_y)
        for kx in range(k_x):
            for ky in range(k_y):
                var col_row = (col_ch_base + kx * k_y + ky) * s_out
                for ux in range(out_x):
                    var ix = ux * stride_x - pad_x + kx * dil_x
                    var col_ux_base = col_row + ux * out_y
                    if ix < 0 or ix >= in_x:
                        unsafe_memset_zero(
                            col_ptr.unsafe_offset(col_ux_base), out_y
                        )
                        continue
                    var in_row_base = in_ch_base + ix * in_y
                    comptime if stride_y == 1 and dil_y == 1:
                        var y_shift = ky - pad_y
                        var uy_min = max(0, -y_shift)
                        var uy_max = min(out_y, in_y - y_shift)
                        if uy_min > 0:
                            unsafe_memset_zero(
                                col_ptr.unsafe_offset(col_ux_base), uy_min
                            )
                        if uy_min < uy_max:
                            unsafe_memcpy(
                                dest=col_ptr.unsafe_offset(
                                    col_ux_base + uy_min
                                ),
                                src=in_ptr.unsafe_offset(
                                    in_row_base + uy_min + y_shift
                                ),
                                count=uy_max - uy_min,
                            )
                        if uy_max < out_y:
                            unsafe_memset_zero(
                                col_ptr.unsafe_offset(col_ux_base + uy_max),
                                out_y - uy_max,
                            )
                    else:
                        for uy in range(out_y):
                            var iy = uy * stride_y - pad_y + ky * dil_y
                            var val = in_ptr[
                                unsafe_offset=in_row_base + iy
                            ] if (iy >= 0 and iy < in_y) else Scalar[dt](0)
                            col_ptr.unsafe_store(col_ux_base + uy, val)


@always_inline
def _col2im_batch[
    dt: DType,
    in_c: Int,
    in_x: Int,
    in_y: Int,
    k_x: Int,
    k_y: Int,
    out_x: Int,
    out_y: Int,
    pad_x: Int,
    pad_y: Int,
    stride_x: Int,
    stride_y: Int,
    dil_x: Int,
    dil_y: Int,
](gx_ptr: MutPointer[Scalar[dt], _], col_ptr: ImmPointer[Scalar[dt], _],):
    """Scatter-accumulate `(C_in * kH * kW, S_out)` columns into `grad_x`."""
    comptime s_out = out_x * out_y
    comptime in_ch_stride = in_x * in_y
    comptime width = nelts_of[dt]()

    for ch in range(in_c):
        var gx_ch_base = ch * in_ch_stride
        var col_ch_base = ch * (k_x * k_y)
        for kx in range(k_x):
            for ky in range(k_y):
                var col_row = (col_ch_base + kx * k_y + ky) * s_out
                for ux in range(out_x):
                    var ix = ux * stride_x - pad_x + kx * dil_x
                    if ix < 0 or ix >= in_x:
                        continue
                    var gx_row_base = gx_ch_base + ix * in_y
                    var col_ux_base = col_row + ux * out_y
                    comptime if stride_y == 1 and dil_y == 1:
                        var y_shift = ky - pad_y
                        var uy_min = max(0, -y_shift)
                        var uy_max = min(out_y, in_y - y_shift)
                        if uy_min < uy_max:
                            var dst = gx_ptr.unsafe_offset(
                                gx_row_base + uy_min + y_shift
                            )
                            var src = col_ptr.unsafe_offset(
                                col_ux_base + uy_min
                            )

                            def acc_vec[w: Int](u: Int) {imm dst, imm src}:
                                dst.unsafe_store(
                                    u,
                                    dst.unsafe_load[width=w](u)
                                    + src.unsafe_load[width=w](u),
                                )

                            vectorize[width](uy_max - uy_min, acc_vec)
                    else:
                        for uy in range(out_y):
                            var iy = uy * stride_y - pad_y + ky * dil_y
                            if iy >= 0 and iy < in_y:
                                gx_ptr[
                                    unsafe_offset=gx_row_base + iy
                                ] += col_ptr[unsafe_offset=col_ux_base + uy]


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
        comptime k_col = in_channels * k_x * k_y
        comptime s_out = out_x * out_y
        comptime in_batch_stride = in_channels * in_x * in_y
        comptime out_batch_stride = out_channels * s_out
        comptime col_size = k_col * s_out
        comptime flops = batch_size * out_channels * s_out * k_col
        comptime width = nelts_of[dt]()
        comptime is_pointwise_1x1 = (
            k_x == 1
            and k_y == 1
            and padding_x == 0
            and padding_y == 0
            and stride_x == 1
            and stride_y == 1
        )

        var inputs_ptr = inputs.data()
        var kernel_ptr = kernel.data()
        var bias_ptr = bias.data()
        var outputs_ptr = outputs.data()

        def add_bias(
            out_b: MutPointer[Scalar[dt], _], bias_p: ImmPointer[Scalar[dt], _]
        ):
            for ch in range(out_channels):
                var row_ptr = out_b.unsafe_offset(ch * s_out)
                var b_val = bias_p[unsafe_offset=ch]

                def add_b[w: Int](u: Int) {imm row_ptr, imm b_val}:
                    row_ptr.unsafe_store(
                        u, row_ptr.unsafe_load[width=w](u) + SIMD[dt, w](b_val)
                    )

                vectorize[width](s_out, add_b)

        comptime if is_pointwise_1x1:
            comptime if batch_size >= 2 and flops >= PARALLEL_GEMM_FLOPS:

                def batch_1x1(
                    batch: Int,
                ) {
                    imm inputs_ptr,
                    imm kernel_ptr,
                    imm bias_ptr,
                    imm outputs_ptr,
                }:
                    var in_b = inputs_ptr.unsafe_offset(batch * in_batch_stride)
                    var out_b = outputs_ptr.unsafe_offset(
                        batch * out_batch_stride
                    )
                    dot_2d[
                        out_channels,
                        s_out,
                        k_col,
                        accumulate=False,
                        parallel=False,
                        dt=dt,
                    ](out_b, kernel_ptr, in_b)
                    add_bias(out_b, bias_ptr)

                parallelize(batch_1x1, batch_size)
            else:
                for batch in range(batch_size):
                    var in_b = inputs_ptr.unsafe_offset(batch * in_batch_stride)
                    var out_b = outputs_ptr.unsafe_offset(
                        batch * out_batch_stride
                    )
                    dot_2d[
                        out_channels,
                        s_out,
                        k_col,
                        accumulate=False,
                        parallel=True,
                        dt=dt,
                    ](out_b, kernel_ptr, in_b)
                    add_bias(out_b, bias_ptr)
        else:

            def run_batch[
                inner_par: Bool
            ](
                batch: Int,
                col_ptr: MutPointer[Scalar[dt], _],
                inputs_p: ImmPointer[Scalar[dt], _],
                kernel_p: ImmPointer[Scalar[dt], _],
                bias_p: ImmPointer[Scalar[dt], _],
                outputs_p: MutPointer[Scalar[dt], _],
            ):
                var in_b = inputs_p.unsafe_offset(batch * in_batch_stride)
                var out_b = outputs_p.unsafe_offset(batch * out_batch_stride)
                _im2col_batch[
                    dt,
                    in_channels,
                    in_x,
                    in_y,
                    k_x,
                    k_y,
                    out_x,
                    out_y,
                    padding_x,
                    padding_y,
                    stride_x,
                    stride_y,
                    dilation_x,
                    dilation_y,
                ](col_ptr, in_b)

                dot_2d[
                    out_channels,
                    s_out,
                    k_col,
                    accumulate=False,
                    parallel=inner_par,
                    dt=dt,
                ](out_b, kernel_p, col_ptr)
                add_bias(out_b, bias_p)

            comptime if batch_size >= 2 and flops >= PARALLEL_GEMM_FLOPS:
                var col_all = List[Scalar[dt]](
                    unsafe_uninit_length=batch_size * col_size
                )
                var col_all_ptr = col_all.unsafe_ptr()

                def batch_work(
                    batch: Int,
                ) {
                    imm col_all_ptr,
                    imm inputs_ptr,
                    imm kernel_ptr,
                    imm bias_ptr,
                    imm outputs_ptr,
                }:
                    run_batch[False](
                        batch,
                        col_all_ptr.unsafe_offset(batch * col_size),
                        inputs_ptr,
                        kernel_ptr,
                        bias_ptr,
                        outputs_ptr,
                    )

                parallelize(batch_work, batch_size)
                _ = col_all^
            else:
                var col = List[Scalar[dt]](unsafe_uninit_length=col_size)
                var col_ptr = col.unsafe_ptr()
                for batch in range(batch_size):
                    run_batch[True](
                        batch,
                        col_ptr,
                        inputs_ptr,
                        kernel_ptr,
                        bias_ptr,
                        outputs_ptr,
                    )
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

        comptime batch_size = input_shape[0]
        comptime in_channels = input_shape[1]
        comptime in_x = input_shape[2]
        comptime in_y = input_shape[3]
        comptime out_channels = ug_shape[1]
        comptime k_x = kernel_shape[2]
        comptime k_y = kernel_shape[3]
        comptime out_x = ug_shape[2]
        comptime out_y = ug_shape[3]
        comptime k_col = in_channels * k_x * k_y
        comptime s_out = out_x * out_y
        comptime in_batch_stride = in_channels * in_x * in_y
        comptime out_batch_stride = out_channels * s_out
        comptime col_size = k_col * s_out
        comptime dw_size = out_channels * k_col
        comptime flops = batch_size * out_channels * s_out * k_col
        comptime acc_dt = accum_dtype[dt]()
        comptime is_pointwise_1x1 = (
            k_x == 1
            and k_y == 1
            and padding_0 == 0
            and padding_1 == 0
            and stride_0 == 1
            and stride_1 == 1
        )

        var res_ptr = grad.data()
        var ug_ptr = ug.data()

        comptime if tensor_id == 0:
            var kernel_ptr = kernel.data()

            comptime if is_pointwise_1x1:
                comptime if batch_size >= 2 and flops >= PARALLEL_GEMM_FLOPS:

                    def dx_1x1(
                        batch: Int,
                    ) {imm res_ptr, imm ug_ptr, imm kernel_ptr}:
                        var ug_b = ug_ptr.unsafe_offset(
                            batch * out_batch_stride
                        )
                        var gx_b = res_ptr.unsafe_offset(
                            batch * in_batch_stride
                        )
                        dot_2d_transpose_t1[
                            k_col,
                            s_out,
                            out_channels,
                            accumulate=True,
                            parallel=False,
                            dt=dt,
                        ](gx_b, kernel_ptr, ug_b)

                    parallelize(dx_1x1, batch_size)
                else:
                    for batch in range(batch_size):
                        var ug_b = ug_ptr.unsafe_offset(
                            batch * out_batch_stride
                        )
                        var gx_b = res_ptr.unsafe_offset(
                            batch * in_batch_stride
                        )
                        dot_2d_transpose_t1[
                            k_col,
                            s_out,
                            out_channels,
                            accumulate=True,
                            parallel=True,
                            dt=dt,
                        ](gx_b, kernel_ptr, ug_b)
            else:

                def run_dx_batch[
                    inner_par: Bool
                ](
                    batch: Int,
                    dcol_ptr: MutPointer[Scalar[dt], _],
                    gx_base: MutPointer[Scalar[dt], _],
                    ug_base: ImmPointer[Scalar[dt], _],
                    kern_p: ImmPointer[Scalar[dt], _],
                ):
                    var ug_b = ug_base.unsafe_offset(batch * out_batch_stride)
                    var gx_b = gx_base.unsafe_offset(batch * in_batch_stride)
                    dot_2d_transpose_t1[
                        k_col,
                        s_out,
                        out_channels,
                        accumulate=False,
                        parallel=inner_par,
                        dt=dt,
                    ](dcol_ptr, kern_p, ug_b)
                    _col2im_batch[
                        dt,
                        in_channels,
                        in_x,
                        in_y,
                        k_x,
                        k_y,
                        out_x,
                        out_y,
                        padding_0,
                        padding_1,
                        stride_0,
                        stride_1,
                        dilation_0,
                        dilation_1,
                    ](gx_b, dcol_ptr)

                comptime if batch_size >= 2 and flops >= PARALLEL_GEMM_FLOPS:
                    var dcol_all = List[Scalar[dt]](
                        unsafe_uninit_length=batch_size * col_size
                    )
                    var dcol_all_ptr = dcol_all.unsafe_ptr()

                    def dx_work(
                        batch: Int,
                    ) {
                        imm dcol_all_ptr,
                        imm res_ptr,
                        imm ug_ptr,
                        imm kernel_ptr,
                    }:
                        run_dx_batch[False](
                            batch,
                            dcol_all_ptr.unsafe_offset(batch * col_size),
                            res_ptr,
                            ug_ptr,
                            kernel_ptr,
                        )

                    parallelize(dx_work, batch_size)
                    _ = dcol_all^
                else:
                    var dcol = List[Scalar[dt]](unsafe_uninit_length=col_size)
                    var dcol_ptr = dcol.unsafe_ptr()
                    for batch in range(batch_size):
                        run_dx_batch[True](
                            batch, dcol_ptr, res_ptr, ug_ptr, kernel_ptr
                        )
                    _ = dcol^

        elif tensor_id == 1:
            var inputs_ptr = inputs.data()
            comptime if batch_size >= 2 and flops >= PARALLEL_GEMM_FLOPS:
                var dw_all = List[Scalar[dt]](
                    unsafe_uninit_length=batch_size * dw_size
                )
                var dw_all_ptr = dw_all.unsafe_ptr()

                comptime if is_pointwise_1x1:

                    def dw_1x1(
                        batch: Int,
                    ) {imm dw_all_ptr, imm inputs_ptr, imm ug_ptr}:
                        var in_b = inputs_ptr.unsafe_offset(
                            batch * in_batch_stride
                        )
                        var ug_b = ug_ptr.unsafe_offset(
                            batch * out_batch_stride
                        )
                        dot_2d_transpose_t2[
                            out_channels,
                            k_col,
                            s_out,
                            accumulate=False,
                            parallel=False,
                            dt=dt,
                        ](dw_all_ptr.unsafe_offset(batch * dw_size), ug_b, in_b)

                    parallelize(dw_1x1, batch_size)
                else:
                    var col_all = List[Scalar[dt]](
                        unsafe_uninit_length=batch_size * col_size
                    )
                    var col_all_ptr = col_all.unsafe_ptr()

                    def dw_work(
                        batch: Int,
                    ) {
                        imm dw_all_ptr,
                        imm col_all_ptr,
                        imm inputs_ptr,
                        imm ug_ptr,
                    }:
                        var in_b = inputs_ptr.unsafe_offset(
                            batch * in_batch_stride
                        )
                        var ug_b = ug_ptr.unsafe_offset(
                            batch * out_batch_stride
                        )
                        var col_b = col_all_ptr.unsafe_offset(batch * col_size)
                        _im2col_batch[
                            dt,
                            in_channels,
                            in_x,
                            in_y,
                            k_x,
                            k_y,
                            out_x,
                            out_y,
                            padding_0,
                            padding_1,
                            stride_0,
                            stride_1,
                            dilation_0,
                            dilation_1,
                        ](col_b, in_b)
                        dot_2d_transpose_t2[
                            out_channels,
                            k_col,
                            s_out,
                            accumulate=False,
                            parallel=False,
                            dt=dt,
                        ](
                            dw_all_ptr.unsafe_offset(batch * dw_size),
                            ug_b,
                            col_b,
                        )

                    parallelize(dw_work, batch_size)
                    _ = col_all^

                for batch in range(batch_size):
                    var dw_b = dw_all_ptr.unsafe_offset(batch * dw_size)

                    def acc_dw[w: Int](idx: Int) {imm res_ptr, imm dw_b}:
                        res_ptr.unsafe_store(
                            idx,
                            res_ptr.unsafe_load[width=w](idx)
                            + dw_b.unsafe_load[width=w](idx),
                        )

                    vectorize[nelts_of[dt]()](dw_size, acc_dw)
                _ = dw_all^
            elif is_pointwise_1x1:
                for batch in range(batch_size):
                    var in_b = inputs_ptr.unsafe_offset(batch * in_batch_stride)
                    var ug_b = ug_ptr.unsafe_offset(batch * out_batch_stride)
                    dot_2d_transpose_t2[
                        out_channels,
                        k_col,
                        s_out,
                        accumulate=True,
                        parallel=True,
                        dt=dt,
                    ](res_ptr, ug_b, in_b)
            else:
                var col = List[Scalar[dt]](unsafe_uninit_length=col_size)
                var col_ptr = col.unsafe_ptr()
                for batch in range(batch_size):
                    var in_b = inputs_ptr.unsafe_offset(batch * in_batch_stride)
                    var ug_b = ug_ptr.unsafe_offset(batch * out_batch_stride)
                    _im2col_batch[
                        dt,
                        in_channels,
                        in_x,
                        in_y,
                        k_x,
                        k_y,
                        out_x,
                        out_y,
                        padding_0,
                        padding_1,
                        stride_0,
                        stride_1,
                        dilation_0,
                        dilation_1,
                    ](col_ptr, in_b)
                    dot_2d_transpose_t2[
                        out_channels,
                        k_col,
                        s_out,
                        accumulate=True,
                        parallel=True,
                        dt=dt,
                    ](res_ptr, ug_b, col_ptr)
                _ = col^

        else:

            def bias_grad(out_ch: Int) {imm res_ptr, imm ug_ptr}:
                var channel_offset = out_ch * s_out
                var sum = Scalar[acc_dt](0)
                for batch in range(batch_size):
                    var batch_offset = batch * out_batch_stride + channel_offset

                    def vec_sum[
                        w: Int
                    ](ux_uy: Int) {mut sum, imm ug_ptr, imm batch_offset}:
                        sum += (
                            ug_ptr.unsafe_load[width=w](batch_offset + ux_uy)
                            .cast[acc_dt]()
                            .reduce_add()
                        )

                    vectorize[nelts_of[dt]()](s_out, vec_sum)

                res_ptr[unsafe_offset=out_ch] += sum.cast[dt]()

            comptime if (
                ug_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD
                and out_channels >= 2
            ):
                parallelize(bias_grad, out_channels)
            else:
                for out_ch in range(out_channels):
                    bias_grad(out_ch)


def get_conv_transpose_result_shape(
    input_shape: TensorShape,
    kernel_shape: TensorShape,
    padding: IndexList[2],
    output_padding: IndexList[2],
    stride: IndexList[2],
    dilation: IndexList[2],
) -> IndexList[2]:
    """Calculates output `(H_out, W_out)` for 2D transposed convolution."""
    if kernel_shape[0] != input_shape[1]:
        abort("CONVTRANSPOSE2D: kernel shape[0] must match input channels")
    for i in range(2):
        var lim = max(stride[i], dilation[i])
        if output_padding[i] < 0 or output_padding[i] >= lim:
            abort(
                "CONVTRANSPOSE2D: output_padding must be in [0, max(stride,"
                " dilation))"
            )
    var out_x = (
        (input_shape[-2] - 1) * stride[0]
        - 2 * padding[0]
        + dilation[0] * (kernel_shape[-2] - 1)
        + output_padding[0]
        + 1
    )
    var out_y = (
        (input_shape[-1] - 1) * stride[1]
        - 2 * padding[1]
        + dilation[1] * (kernel_shape[-1] - 1)
        + output_padding[1]
        + 1
    )
    if out_x <= 0 or out_y <= 0:
        abort("CONVTRANSPOSE2D: computed output spatial size must be > 0")
    return IndexList[2](out_x, out_y)


struct CONVTRANSPOSE2D:
    """2D transposed convolution over NCHW tensors via GEMM + col2im/im2col."""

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
        var output_padding = (
            attributes["output_padding"]
            .or_else(Attribute("output_padding", IndexList[2](0, 0)))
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
        var res = get_conv_transpose_result_shape(
            input_shape,
            kernel_shape,
            padding,
            output_padding,
            stride,
            dilation,
        )
        return TensorShape(input_shape[0], kernel_shape[1], res[0], res[1])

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
        """Perform 2D transposed convolution on NCHW tensors."""
        comptime padding = attributes["padding"].or_else(
            Attribute("padding", IndexList[2](0, 0))
        ).to_static[2]()
        comptime stride = attributes["stride"].or_else(
            Attribute("stride", IndexList[2](1, 1))
        ).to_static[2]()
        comptime dilation = attributes["dilation"].or_else(
            Attribute("dilation", IndexList[2](1, 1))
        ).to_static[2]()
        comptime output_shape = Self.result_shape(
            input_shape, kernel_shape, bias_shape, attributes
        )
        comptime batch_size = input_shape[0]
        comptime in_channels = input_shape[1]
        comptime in_x = input_shape[2]
        comptime in_y = input_shape[3]
        comptime out_channels = kernel_shape[1]
        comptime k_x = kernel_shape[2]
        comptime k_y = kernel_shape[3]
        comptime out_x = output_shape[2]
        comptime out_y = output_shape[3]
        comptime k_col = out_channels * k_x * k_y
        comptime s_in = in_x * in_y
        comptime s_out = out_x * out_y
        comptime in_batch_stride = in_channels * s_in
        comptime out_batch_stride = out_channels * s_out
        comptime col_size = k_col * s_in
        comptime flops = batch_size * in_channels * s_in * k_col
        comptime width = nelts_of[dt]()

        var inputs_ptr = inputs.data()
        var kernel_ptr = kernel.data()
        var bias_ptr = bias.data()
        var outputs_ptr = outputs.data()

        def run_batch[
            inner_par: Bool
        ](
            batch: Int,
            col_ptr: MutPointer[Scalar[dt], _],
            inputs_p: ImmPointer[Scalar[dt], _],
            kernel_p: ImmPointer[Scalar[dt], _],
            bias_p: ImmPointer[Scalar[dt], _],
            outputs_p: MutPointer[Scalar[dt], _],
        ):
            var in_b = inputs_p.unsafe_offset(batch * in_batch_stride)
            var out_b = outputs_p.unsafe_offset(batch * out_batch_stride)
            dot_2d_transpose_t1[
                k_col,
                s_in,
                in_channels,
                accumulate=False,
                parallel=inner_par,
                dt=dt,
            ](col_ptr, kernel_p, in_b)
            for ch in range(out_channels):
                var row_ptr = out_b.unsafe_offset(ch * s_out)
                var b_val = bias_p[unsafe_offset=ch]

                def fill_b[w: Int](u: Int) {imm row_ptr, imm b_val}:
                    row_ptr.unsafe_store(u, SIMD[dt, w](b_val))

                vectorize[width](s_out, fill_b)
            _col2im_batch[
                dt,
                out_channels,
                out_x,
                out_y,
                k_x,
                k_y,
                in_x,
                in_y,
                padding[0],
                padding[1],
                stride[0],
                stride[1],
                dilation[0],
                dilation[1],
            ](out_b, col_ptr)

        comptime if batch_size >= 2 and flops >= PARALLEL_GEMM_FLOPS:
            var col_all = List[Scalar[dt]](
                unsafe_uninit_length=batch_size * col_size
            )
            var col_all_ptr = col_all.unsafe_ptr()

            def batch_work(
                batch: Int,
            ) {
                imm col_all_ptr,
                imm inputs_ptr,
                imm kernel_ptr,
                imm bias_ptr,
                imm outputs_ptr,
            }:
                run_batch[False](
                    batch,
                    col_all_ptr.unsafe_offset(batch * col_size),
                    inputs_ptr,
                    kernel_ptr,
                    bias_ptr,
                    outputs_ptr,
                )

            parallelize(batch_work, batch_size)
            _ = col_all^
        else:
            var col = List[Scalar[dt]](unsafe_uninit_length=col_size)
            var col_ptr = col.unsafe_ptr()
            for batch in range(batch_size):
                run_batch[True](
                    batch,
                    col_ptr,
                    inputs_ptr,
                    kernel_ptr,
                    bias_ptr,
                    outputs_ptr,
                )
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
        """Backward pass of 2D transposed convolution."""
        comptime padding = attributes["padding"].or_else(
            Attribute("padding", IndexList[2](0, 0))
        ).to_static[2]()
        comptime stride = attributes["stride"].or_else(
            Attribute("stride", IndexList[2](1, 1))
        ).to_static[2]()
        comptime dilation = attributes["dilation"].or_else(
            Attribute("dilation", IndexList[2](1, 1))
        ).to_static[2]()
        comptime batch_size = input_shape[0]
        comptime in_channels = input_shape[1]
        comptime in_x = input_shape[2]
        comptime in_y = input_shape[3]
        comptime out_channels = ug_shape[1]
        comptime k_x = kernel_shape[2]
        comptime k_y = kernel_shape[3]
        comptime out_x = ug_shape[2]
        comptime out_y = ug_shape[3]
        comptime k_col = out_channels * k_x * k_y
        comptime s_in = in_x * in_y
        comptime s_out = out_x * out_y
        comptime in_batch_stride = in_channels * s_in
        comptime out_batch_stride = out_channels * s_out
        comptime col_size = k_col * s_in
        comptime dw_size = in_channels * k_col
        comptime flops = batch_size * in_channels * s_in * k_col
        comptime acc_dt = accum_dtype[dt]()

        var res_ptr = grad.data()
        var ug_ptr = ug.data()

        comptime if tensor_id == 0:
            var kernel_ptr = kernel.data()

            def run_dx_batch[
                inner_par: Bool
            ](
                batch: Int,
                col_ptr: MutPointer[Scalar[dt], _],
                gx_base: MutPointer[Scalar[dt], _],
                ug_base: ImmPointer[Scalar[dt], _],
                kern_p: ImmPointer[Scalar[dt], _],
            ):
                var ug_b = ug_base.unsafe_offset(batch * out_batch_stride)
                var gx_b = gx_base.unsafe_offset(batch * in_batch_stride)
                _im2col_batch[
                    dt,
                    out_channels,
                    out_x,
                    out_y,
                    k_x,
                    k_y,
                    in_x,
                    in_y,
                    padding[0],
                    padding[1],
                    stride[0],
                    stride[1],
                    dilation[0],
                    dilation[1],
                ](col_ptr, ug_b)
                dot_2d[
                    in_channels,
                    s_in,
                    k_col,
                    accumulate=True,
                    parallel=inner_par,
                    dt=dt,
                ](gx_b, kern_p, col_ptr)

            comptime if batch_size >= 2 and flops >= PARALLEL_GEMM_FLOPS:
                var col_all = List[Scalar[dt]](
                    unsafe_uninit_length=batch_size * col_size
                )
                var col_all_ptr = col_all.unsafe_ptr()

                def dx_work(
                    batch: Int,
                ) {imm col_all_ptr, imm res_ptr, imm ug_ptr, imm kernel_ptr}:
                    run_dx_batch[False](
                        batch,
                        col_all_ptr.unsafe_offset(batch * col_size),
                        res_ptr,
                        ug_ptr,
                        kernel_ptr,
                    )

                parallelize(dx_work, batch_size)
                _ = col_all^
            else:
                var col = List[Scalar[dt]](unsafe_uninit_length=col_size)
                var col_ptr = col.unsafe_ptr()
                for batch in range(batch_size):
                    run_dx_batch[True](
                        batch, col_ptr, res_ptr, ug_ptr, kernel_ptr
                    )
                _ = col^

        elif tensor_id == 1:
            var inputs_ptr = inputs.data()
            comptime if batch_size >= 2 and flops >= PARALLEL_GEMM_FLOPS:
                var dw_all = List[Scalar[dt]](
                    unsafe_uninit_length=batch_size * dw_size
                )
                var dw_all_ptr = dw_all.unsafe_ptr()
                var col_all = List[Scalar[dt]](
                    unsafe_uninit_length=batch_size * col_size
                )
                var col_all_ptr = col_all.unsafe_ptr()

                def dw_work(
                    batch: Int,
                ) {
                    imm dw_all_ptr,
                    imm col_all_ptr,
                    imm inputs_ptr,
                    imm ug_ptr,
                }:
                    var in_b = inputs_ptr.unsafe_offset(batch * in_batch_stride)
                    var ug_b = ug_ptr.unsafe_offset(batch * out_batch_stride)
                    var col_b = col_all_ptr.unsafe_offset(batch * col_size)
                    _im2col_batch[
                        dt,
                        out_channels,
                        out_x,
                        out_y,
                        k_x,
                        k_y,
                        in_x,
                        in_y,
                        padding[0],
                        padding[1],
                        stride[0],
                        stride[1],
                        dilation[0],
                        dilation[1],
                    ](col_b, ug_b)
                    dot_2d_transpose_t2[
                        in_channels,
                        k_col,
                        s_in,
                        accumulate=False,
                        parallel=False,
                        dt=dt,
                    ](
                        dw_all_ptr.unsafe_offset(batch * dw_size),
                        in_b,
                        col_b,
                    )

                parallelize(dw_work, batch_size)
                _ = col_all^
                for batch in range(batch_size):
                    var dw_b = dw_all_ptr.unsafe_offset(batch * dw_size)

                    def acc_dw[w: Int](idx: Int) {imm res_ptr, imm dw_b}:
                        res_ptr.unsafe_store(
                            idx,
                            res_ptr.unsafe_load[width=w](idx)
                            + dw_b.unsafe_load[width=w](idx),
                        )

                    vectorize[nelts_of[dt]()](dw_size, acc_dw)
                _ = dw_all^
            else:
                var col = List[Scalar[dt]](unsafe_uninit_length=col_size)
                var col_ptr = col.unsafe_ptr()
                for batch in range(batch_size):
                    var in_b = inputs_ptr.unsafe_offset(batch * in_batch_stride)
                    var ug_b = ug_ptr.unsafe_offset(batch * out_batch_stride)
                    _im2col_batch[
                        dt,
                        out_channels,
                        out_x,
                        out_y,
                        k_x,
                        k_y,
                        in_x,
                        in_y,
                        padding[0],
                        padding[1],
                        stride[0],
                        stride[1],
                        dilation[0],
                        dilation[1],
                    ](col_ptr, ug_b)
                    dot_2d_transpose_t2[
                        in_channels,
                        k_col,
                        s_in,
                        accumulate=True,
                        parallel=True,
                        dt=dt,
                    ](res_ptr, in_b, col_ptr)
                _ = col^

        else:

            def bias_grad(out_ch: Int) {imm res_ptr, imm ug_ptr}:
                var channel_offset = out_ch * s_out
                var sum = Scalar[acc_dt](0)
                for batch in range(batch_size):
                    var batch_offset = batch * out_batch_stride + channel_offset

                    def vec_sum[
                        w: Int
                    ](ux_uy: Int) {mut sum, imm ug_ptr, imm batch_offset}:
                        sum += (
                            ug_ptr.unsafe_load[width=w](batch_offset + ux_uy)
                            .cast[acc_dt]()
                            .reduce_add()
                        )

                    vectorize[nelts_of[dt]()](s_out, vec_sum)

                res_ptr[unsafe_offset=out_ch] += sum.cast[dt]()

            comptime if (
                ug_shape.num_elements() >= PARALLEL_ELEM_THRESHOLD
                and out_channels >= 2
            ):
                parallelize(bias_grad, out_channels)
            else:
                for out_ch in range(out_channels):
                    bias_grad(out_ch)
