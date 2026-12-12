from std.memory import unsafe_memcpy

from magma import Symbol, Tensor, TensorShape, dtype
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
        attributes: AttributeVector
    ](inputs: List[Symbol], outputs: List[Symbol], mut parameters: Parameters,):
        comptime dim = attributes["dim"].or_else(Attribute("dim", 0)).to_int()
        var n_chunks = Self.calc_chunks(inputs[0].shape, dim)

        var chunks = List[Int]()
        var chunk_offsets: List[Int] = [0]
        for i in range(len(inputs)):
            chunks.append(inputs[i].shape.num_elements() // n_chunks)
            chunk_offsets.append(chunk_offsets[i] + chunks[i])

        var out_ptr = parameters.tensors.mut_ptr(outputs[0])[].data()
        for i in range(n_chunks):
            for j in range(len(inputs)):
                var in_ptr = parameters.tensors.imm_ptr(inputs[j])[].data()
                unsafe_memcpy(
                    dest=out_ptr.unsafe_offset(
                        i * chunk_offsets[len(inputs)] + chunk_offsets[j]
                    ),
                    src=in_ptr.unsafe_offset(i * chunks[j]),
                    count=chunks[j],
                )

    @staticmethod
    def backward[
        input_id: Int, attributes: AttributeVector
    ](
        inputs: List[Symbol],
        outputs: List[Symbol],
        mut parameters: Parameters,
    ) -> Tensor[dtype]:
        comptime dim = attributes["dim"].or_else(Attribute("dim", 0)).to_int()
        var n_chunks = Self.calc_chunks(inputs[0].shape, dim)

        var chunks = List[Int]()
        var chunk_offsets: List[Int] = [0]
        for i in range(len(inputs)):
            chunks.append(inputs[i].shape.num_elements() // n_chunks)
            chunk_offsets.append(chunk_offsets[i] + chunks[i])

        var res_grad = Tensor[dtype](inputs[input_id].shape)
        for i in range(n_chunks):
            unsafe_memcpy(
                dest=res_grad.data().unsafe_offset(i * chunks[input_id]),
                src=parameters.grads[outputs[0]]
                .data()
                .unsafe_offset(
                    i * chunk_offsets[len(inputs)] + chunk_offsets[input_id]
                ),
                count=chunks[input_id],
            )

        return res_grad^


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
        attributes: AttributeVector
    ](inputs: List[Symbol], outputs: List[Symbol], mut parameters: Parameters,):
        comptime dim = attributes["dim"].or_else(Attribute("dim", 0)).to_int()
        var n_chunks = Self.calc_chunks(inputs[0].shape, dim)

        var chunks = List[Int]()
        var chunk_offsets: List[Int] = [0]
        for i in range(len(outputs)):
            chunks.append(outputs[i].shape.num_elements() // n_chunks)
            chunk_offsets.append(chunk_offsets[i] + chunks[i])

        var in_ptr = parameters.tensors.imm_ptr(inputs[0])[].data()
        for i in range(n_chunks):
            for j in range(len(outputs)):
                var out_ptr = parameters.tensors.mut_ptr(outputs[j])[].data()
                unsafe_memcpy(
                    dest=out_ptr.unsafe_offset(i * chunks[j]),
                    src=in_ptr.unsafe_offset(
                        i * chunk_offsets[len(outputs)] + chunk_offsets[j]
                    ),
                    count=chunks[j],
                )

    @staticmethod
    def backward[
        input_id: Int, attributes: AttributeVector
    ](
        inputs: List[Symbol],
        outputs: List[Symbol],
        mut parameters: Parameters,
    ) -> Tensor[dtype]:
        comptime dim = attributes["dim"].or_else(Attribute("dim", 0)).to_int()
        var n_chunks = Self.calc_chunks(inputs[0].shape, dim)

        var chunks = List[Int]()
        var chunk_offsets: List[Int] = [0]
        for i in range(len(outputs)):
            chunks.append(outputs[i].shape.num_elements() // n_chunks)
            chunk_offsets.append(chunk_offsets[i] + chunks[i])

        var res_grad = Tensor[dtype](inputs[input_id].shape)

        for i in range(n_chunks):
            for j in range(len(outputs)):
                unsafe_memcpy(
                    dest=res_grad.data().unsafe_offset(
                        i * chunk_offsets[len(outputs)] + chunk_offsets[j]
                    ),
                    src=parameters.grads[outputs[j]]
                    .data()
                    .unsafe_offset(i * chunks[j]),
                    count=chunks[j],
                )

        return res_grad^
