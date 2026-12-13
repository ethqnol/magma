from std.algorithm.functional import vectorize
from std.memory import unsafe_memcpy

from magma import MutTensorView, Symbol, Tensor, TensorShape, dtype, nelts_of
from magma.autograd.attributes import Attribute, AttributeVector
from magma.nn.model import Parameters

from ..attributes import Attribute, AttributeVector


struct CONCAT:
    @staticmethod
    def result_shape(
        input_shapes: List[TensorShape], attributes: AttributeVector
    ) -> List[TensorShape]:
        var dim = attributes["dim"].or_else(Attribute("dim", 0)).to_int()

        var concat_size: Int = 0
        for i in range(len(input_shapes)):
            concat_size += input_shapes[i][dim]

        var res_shape = input_shapes[0]
        res_shape[dim] = concat_size

        var res: List[TensorShape] = [res_shape]
        return res^

    @staticmethod
    def calc_chunks(shape: TensorShape, dim: Int) -> Int:
        var chunks = 1
        for i in range(dim):
            chunks *= shape[i]
        return chunks

    @staticmethod
    def forward[
        dt: DType,
        attributes: AttributeVector,
    ](inputs: List[Symbol], outputs: List[Symbol], mut parameters: Parameters,):
        comptime dim = attributes["dim"].or_else(Attribute("dim", 0)).to_int()
        var n_chunks = Self.calc_chunks(inputs[0].shape, dim)

        var chunks = List[Int]()
        var chunk_offsets: List[Int] = [0]
        for i in range(len(inputs)):
            chunks.append(inputs[i].shape.num_elements() // n_chunks)
            chunk_offsets.append(chunk_offsets[i] + chunks[i])

        # SAFETY: `outputs[0]` and `inputs[j]` are distinct symbols in `tensors`.
        var out_ptr = parameters.tensors.unsafe_disjoint_mut_view[dt](
            outputs[0]
        ).data()
        for i in range(n_chunks):
            for j in range(len(inputs)):
                var in_ptr = parameters.tensors.unsafe_disjoint_imm_view[dt](
                    inputs[j]
                ).data()
                unsafe_memcpy(
                    dest=out_ptr.unsafe_offset(
                        i * chunk_offsets[len(inputs)] + chunk_offsets[j]
                    ),
                    src=in_ptr.unsafe_offset(i * chunks[j]),
                    count=chunks[j],
                )

    @staticmethod
    def backward[
        dt: DType,
        //,
        input_id: Int,
        attributes: AttributeVector,
    ](
        inputs: List[Symbol],
        outputs: List[Symbol],
        grad: MutTensorView[dt, _],
        mut parameters: Parameters,
    ):
        comptime dim = attributes["dim"].or_else(Attribute("dim", 0)).to_int()
        var n_chunks = Self.calc_chunks(inputs[0].shape, dim)

        var chunks = List[Int]()
        var chunk_offsets: List[Int] = [0]
        for i in range(len(inputs)):
            chunks.append(inputs[i].shape.num_elements() // n_chunks)
            chunk_offsets.append(chunk_offsets[i] + chunks[i])

        var grad_ptr = grad.data()
        # SAFETY: `outputs[0]` is a distinct symbol from `inputs[input_id]` (`grad`).
        var out_ptr = parameters.grads.unsafe_disjoint_imm_view[dt](
            outputs[0]
        ).data()
        var chunk_len = chunks[input_id]
        var total_chunk = chunk_offsets[len(inputs)]
        var in_offset = chunk_offsets[input_id]
        for i in range(n_chunks):
            var dst = grad_ptr.unsafe_offset(i * chunk_len)
            var src = out_ptr.unsafe_offset(i * total_chunk + in_offset)

            def vec_add[w: Int](k: Int) {imm dst, imm src}:
                dst.unsafe_store(
                    k,
                    dst.unsafe_load[width=w](k) + src.unsafe_load[width=w](k),
                )

            vectorize[nelts_of[dt]()](chunk_len, vec_add)


struct SPLIT:
    @staticmethod
    def result_shape(
        input_shapes: List[TensorShape], attributes: AttributeVector
    ) -> List[TensorShape]:
        var dim = attributes["dim"].or_else(Attribute("dim", 0)).to_int()
        var sections = (
            attributes["sections"]
            .or_else(Attribute("sections", TensorShape()))
            .to_shape()
        )

        var res_shapes = List[TensorShape]()
        for i in range(sections.rank()):
            var new_shape = input_shapes[0]
            new_shape[dim] = sections[i]
            res_shapes.append(new_shape)

        return res_shapes^

    @staticmethod
    def calc_chunks(shape: TensorShape, dim: Int) -> Int:
        var chunks = 1
        for i in range(dim):
            chunks *= shape[i]
        return chunks

    @staticmethod
    def forward[
        dt: DType,
        attributes: AttributeVector,
    ](inputs: List[Symbol], outputs: List[Symbol], mut parameters: Parameters,):
        comptime dim = attributes["dim"].or_else(Attribute("dim", 0)).to_int()
        var n_chunks = Self.calc_chunks(inputs[0].shape, dim)

        var chunks = List[Int]()
        var chunk_offsets: List[Int] = [0]
        for i in range(len(outputs)):
            chunks.append(outputs[i].shape.num_elements() // n_chunks)
            chunk_offsets.append(chunk_offsets[i] + chunks[i])

        # SAFETY: `inputs[0]` and `outputs[j]` are distinct symbols in `tensors`.
        var in_ptr = parameters.tensors.unsafe_disjoint_imm_view[dt](
            inputs[0]
        ).data()
        for i in range(n_chunks):
            for j in range(len(outputs)):
                var out_ptr = parameters.tensors.unsafe_disjoint_mut_view[dt](
                    outputs[j]
                ).data()
                unsafe_memcpy(
                    dest=out_ptr.unsafe_offset(i * chunks[j]),
                    src=in_ptr.unsafe_offset(
                        i * chunk_offsets[len(outputs)] + chunk_offsets[j]
                    ),
                    count=chunks[j],
                )

    @staticmethod
    def backward[
        dt: DType,
        //,
        input_id: Int,
        attributes: AttributeVector,
    ](
        inputs: List[Symbol],
        outputs: List[Symbol],
        grad: MutTensorView[dt, _],
        mut parameters: Parameters,
    ):
        comptime dim = attributes["dim"].or_else(Attribute("dim", 0)).to_int()
        var n_chunks = Self.calc_chunks(inputs[0].shape, dim)

        var chunks = List[Int]()
        var chunk_offsets: List[Int] = [0]
        for i in range(len(outputs)):
            chunks.append(outputs[i].shape.num_elements() // n_chunks)
            chunk_offsets.append(chunk_offsets[i] + chunks[i])

        var grad_ptr = grad.data()
        var total_chunk = chunk_offsets[len(outputs)]

        for i in range(n_chunks):
            for j in range(len(outputs)):
                var dst = grad_ptr.unsafe_offset(
                    i * total_chunk + chunk_offsets[j]
                )
                # SAFETY: `outputs[j]` is distinct from `inputs[0]` (`grad`).
                var src = (
                    parameters.grads.unsafe_disjoint_imm_view[dt](outputs[j])
                    .data()
                    .unsafe_offset(i * chunks[j])
                )

                def vec_add[w: Int](k: Int) {imm dst, imm src}:
                    dst.unsafe_store(
                        k,
                        dst.unsafe_load[width=w](k)
                        + src.unsafe_load[width=w](k),
                    )

                vectorize[nelts_of[dt]()](chunks[j], vec_add)
