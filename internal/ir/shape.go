package ir

import "fmt"

// InferShape computes the output shape for an operator given the shapes of
// its inputs in order. The generator only builds operators whose shapes are
// accepted here, so the same function is the single source of truth for
// graph construction and validation.
func InferShape(opType string, attrs Attrs, in [][]int) ([]int, error) {
	switch opType {
	case "conv2d", "depthwise_conv2d":
		if len(in) < 2 {
			return nil, fmt.Errorf("%s: need input and weight", opType)
		}
		x, w := in[0], in[1]
		if len(x) != 4 || len(w) != 4 {
			return nil, fmt.Errorf("%s: expect rank-4 tensors, got %v and %v", opType, x, w)
		}
		stride := attrs.Int("stride", 1)
		pad := attrs.Int("pad", 0)
		kh, kw := w[2], w[3]
		ho := (x[2]+2*pad-kh)/stride + 1
		wo := (x[3]+2*pad-kw)/stride + 1
		if ho <= 0 || wo <= 0 {
			return nil, fmt.Errorf("%s: non-positive output shape", opType)
		}
		outCh := w[0]
		if opType == "depthwise_conv2d" {
			// depthwise weight layout is [C,1,R,S]; channels stay unchanged.
			outCh = x[1]
		}
		return []int{x[0], outCh, ho, wo}, nil

	case "matmul":
		if len(in) != 2 || len(in[0]) != 2 || len(in[1]) != 2 {
			return nil, fmt.Errorf("matmul: expect two rank-2 tensors, got %v", in)
		}
		if in[0][1] != in[1][0] {
			return nil, fmt.Errorf("matmul: inner dims mismatch %v x %v", in[0], in[1])
		}
		return []int{in[0][0], in[1][1]}, nil

	case "relu", "sigmoid", "tanh", "softmax", "batchnorm":
		if len(in) == 0 {
			return nil, fmt.Errorf("%s: missing input", opType)
		}
		return append([]int(nil), in[0]...), nil

	case "add", "mul":
		if len(in) != 2 {
			return nil, fmt.Errorf("%s: expect two inputs", opType)
		}
		if !sameShape(in[0], in[1]) {
			return nil, fmt.Errorf("%s: shape mismatch %v vs %v", opType, in[0], in[1])
		}
		return append([]int(nil), in[0]...), nil

	case "pool2d":
		if len(in) != 1 || len(in[0]) != 4 {
			return nil, fmt.Errorf("pool2d: expect one rank-4 tensor")
		}
		k := attrs.Int("kernel", 2)
		stride := attrs.Int("stride", k)
		pad := attrs.Int("pad", 0)
		x := in[0]
		ho := (x[2]+2*pad-k)/stride + 1
		wo := (x[3]+2*pad-k)/stride + 1
		if ho <= 0 || wo <= 0 {
			return nil, fmt.Errorf("pool2d: non-positive output shape")
		}
		return []int{x[0], x[1], ho, wo}, nil

	case "reshape":
		target := attrs.Ints("shape", nil)
		if len(target) == 0 {
			return nil, fmt.Errorf("reshape: missing target shape")
		}
		prod := 1
		for _, d := range target {
			if d <= 0 {
				return nil, fmt.Errorf("reshape: unsupported dim %d", d)
			}
			prod *= d
		}
		inProd := 1
		for _, d := range in[0] {
			inProd *= d
		}
		if prod != inProd {
			return nil, fmt.Errorf("reshape: element count %d != %d", inProd, prod)
		}
		return append([]int(nil), target...), nil

	case "transpose":
		perm := attrs.Ints("perm", nil)
		if len(perm) != len(in[0]) {
			return nil, fmt.Errorf("transpose: perm rank mismatch")
		}
		out := make([]int, len(perm))
		for i, p := range perm {
			if p < 0 || p >= len(in[0]) {
				return nil, fmt.Errorf("transpose: perm out of range")
			}
			out[i] = in[0][p]
		}
		return out, nil

	case "concat":
		axis := attrs.Int("axis", 0)
		if len(in) < 2 || axis < 0 || axis >= len(in[0]) {
			return nil, fmt.Errorf("concat: bad axis or inputs")
		}
		out := append([]int(nil), in[0]...)
		for _, s := range in[1:] {
			if len(s) != len(out) {
				return nil, fmt.Errorf("concat: rank mismatch")
			}
			for d := range s {
				if d == axis {
					continue
				}
				if s[d] != out[d] {
					return nil, fmt.Errorf("concat: non-axis dim mismatch")
				}
			}
			out[axis] += s[axis]
		}
		return out, nil

	default:
		return nil, fmt.Errorf("unknown op type %q", opType)
	}
}

func sameShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// SupportedOps is the catalogue of operator types the compiler understands.
var SupportedOps = []string{
	"conv2d", "depthwise_conv2d", "matmul",
	"relu", "sigmoid", "tanh", "softmax",
	"add", "mul", "pool2d", "batchnorm",
	"reshape", "transpose", "concat",
}
