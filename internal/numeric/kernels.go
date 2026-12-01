package numeric

import (
	"math"

	"mushroomcc/internal/ir"
)

// Kernel executes one operator. in holds already-cast input values in the
// op's declared input order; the returned value is unrounded — callers
// apply the output storage cast so precision noise lands in one place.
func Kernel(op *ir.Op, in []*Value) *Value {
	inShapes := make([][]int, len(in))
	for i, v := range in {
		inShapes[i] = v.Shape
	}
	outShape, err := ir.InferShape(op.Type, op.Attrs, inShapes)
	if err != nil {
		panic("numeric: shape inference failed for " + op.Name + ": " + err.Error())
	}
	var out *Value
	switch op.Type {
	case "conv2d":
		out = conv2d(op, in, false)
	case "depthwise_conv2d":
		out = conv2d(op, in, true)
	case "matmul":
		out = matmul(op, in)
	case "relu":
		out = elemwise1(in[0], func(v float64) float64 {
			if v > 0 {
				return v
			}
			return 0
		})
	case "sigmoid":
		out = elemwise1(in[0], func(v float64) float64 {
			return 1 / (1 + math.Exp(-v))
		})
	case "tanh":
		out = elemwise1(in[0], math.Tanh)
	case "softmax":
		out = softmax(in[0])
	case "add":
		out = elemwise2(in[0], in[1], func(a, b float64) float64 { return a + b })
	case "mul":
		out = elemwise2(in[0], in[1], func(a, b float64) float64 { return a * b })
	case "pool2d":
		out = pool(op, in[0])
	case "batchnorm":
		out = batchnorm(op, in)
	case "reshape":
		out = &Value{Data: append([]float64(nil), in[0].Data...)}
	case "transpose":
		out = transpose(op, in[0])
	case "concat":
		out = concat(op, in)
	default:
		panic("numeric: unknown op " + op.Type)
	}
	out.Shape = outShape
	return out
}

func elemwise1(x *Value, f func(float64) float64) *Value {
	out := make([]float64, len(x.Data))
	for i, v := range x.Data {
		out[i] = f(v)
	}
	return &Value{Data: out}
}

func elemwise2(a, b *Value, f func(float64, float64) float64) *Value {
	out := make([]float64, len(a.Data))
	for i := range a.Data {
		out[i] = f(a.Data[i], b.Data[i])
	}
	return &Value{Data: out}
}

// conv2d handles standard and depthwise convolution with NCHW layout.
// Weight layout: standard [OC,IC,R,S], depthwise [C,1,R,S].
func conv2d(op *ir.Op, in []*Value, depthwise bool) *Value {
	x, w := in[0], in[1]
	xShape, wShape := x.Shape, w.Shape
	n, c, h, wid := xShape[0], xShape[1], xShape[2], xShape[3]
	oc := wShape[0]
	kh, kw := wShape[2], wShape[3]
	stride := op.Attrs.Int("stride", 1)
	pad := op.Attrs.Int("pad", 0)
	ho := (h+2*pad-kh)/stride + 1
	wo := (wid+2*pad-kw)/stride + 1
	out := make([]float64, n*oc*ho*wo)
	idx := func(s []int, i0, i1, i2, i3 int) int {
		return ((i0*s[1]+i1)*s[2]+i2)*s[3] + i3
	}
	for b := 0; b < n; b++ {
		for o := 0; o < oc; o++ {
			for i := 0; i < ho; i++ {
				for j := 0; j < wo; j++ {
					acc := 0.0
					for r := 0; r < kh; r++ {
						for s := 0; s < kw; s++ {
							ih := i*stride + r - pad
							iw := j*stride + s - pad
							if ih < 0 || ih >= h || iw < 0 || iw >= wid {
								continue
							}
							if depthwise {
								acc += x.Data[idx(xShape, b, o, ih, iw)] * w.Data[idx(wShape, o, 0, r, s)]
							} else {
								for ic := 0; ic < c; ic++ {
									acc += x.Data[idx(xShape, b, ic, ih, iw)] * w.Data[idx(wShape, o, ic, r, s)]
								}
							}
						}
					}
					out[idx([]int{n, oc, ho, wo}, b, o, i, j)] = acc
				}
			}
		}
	}
	if len(in) == 3 { // bias
		bias := in[2].Data
		for b := 0; b < n; b++ {
			for o := 0; o < oc; o++ {
				base := ((b*oc + o) * ho) * wo
				for p := 0; p < ho*wo; p++ {
					out[base+p] += bias[o]
				}
			}
		}
	}
	return &Value{Data: out}
}

func matmul(op *ir.Op, in []*Value) *Value {
	a, b := in[0], in[1]
	m, k := a.Shape[0], a.Shape[1]
	n := b.Shape[1]
	out := make([]float64, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			acc := 0.0
			for p := 0; p < k; p++ {
				acc += a.Data[i*k+p] * b.Data[p*n+j]
			}
			out[i*n+j] = acc
		}
	}
	if len(in) == 3 {
		bias := in[2].Data
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				out[i*n+j] += bias[j]
			}
		}
	}
	return &Value{Data: out}
}

func softmax(x *Value) *Value {
	shape := x.Shape
	// softmax over the last dimension, independently for every leading row.
	rowLen := shape[len(shape)-1]
	rows := len(x.Data) / rowLen
	out := make([]float64, len(x.Data))
	for r := 0; r < rows; r++ {
		base := r * rowLen
		m := math.Inf(-1)
		for i := 0; i < rowLen; i++ {
			if x.Data[base+i] > m {
				m = x.Data[base+i]
			}
		}
		sum := 0.0
		for i := 0; i < rowLen; i++ {
			v := math.Exp(x.Data[base+i] - m)
			out[base+i] = v
			sum += v
		}
		for i := 0; i < rowLen; i++ {
			out[base+i] /= sum
		}
	}
	return &Value{Data: out}
}

func pool(op *ir.Op, x *Value) *Value {
	shape := x.Shape
	n, c, h, w := shape[0], shape[1], shape[2], shape[3]
	k := op.Attrs.Int("kernel", 2)
	stride := op.Attrs.Int("stride", k)
	pad := op.Attrs.Int("pad", 0)
	ho := (h+2*pad-k)/stride + 1
	wo := (w+2*pad-k)/stride + 1
	out := make([]float64, n*c*ho*wo)
	idx := func(s []int, i0, i1, i2, i3 int) int {
		return ((i0*s[1]+i1)*s[2]+i2)*s[3] + i3
	}
	for b := 0; b < n; b++ {
		for ch := 0; ch < c; ch++ {
			for i := 0; i < ho; i++ {
				for j := 0; j < wo; j++ {
					m := math.Inf(-1)
					for r := 0; r < k; r++ {
						for s := 0; s < k; s++ {
							ih := i*stride + r - pad
							iw := j*stride + s - pad
							if ih < 0 || ih >= h || iw < 0 || iw >= w {
								continue
							}
							if v := x.Data[idx(shape, b, ch, ih, iw)]; v > m {
								m = v
							}
						}
					}
					out[idx([]int{n, c, ho, wo}, b, ch, i, j)] = m
				}
			}
		}
	}
	return &Value{Data: out}
}

// batchnorm implements inference-mode normalization:
// y = scale * (x - mean) / sqrt(var + eps) + offset, per channel (axis 1).
func batchnorm(op *ir.Op, in []*Value) *Value {
	x, scale, offset, mean, variance := in[0], in[1], in[2], in[3], in[4]
	shape := x.Shape
	n, c, h, w := shape[0], shape[1], shape[2], shape[3]
	eps := op.Attrs.Float("eps", 1e-3)
	out := make([]float64, len(x.Data))
	for b := 0; b < n; b++ {
		for ch := 0; ch < c; ch++ {
			f := scale.Data[ch] / math.Sqrt(variance.Data[ch]+eps)
			base := ((b*c + ch) * h) * w
			for p := 0; p < h*w; p++ {
				out[base+p] = f*(x.Data[base+p]-mean.Data[ch]) + offset.Data[ch]
			}
		}
	}
	return &Value{Data: out}
}

func transpose(op *ir.Op, x *Value) *Value {
	perm := op.Attrs.Ints("perm", nil)
	inShape := x.Shape
	rank := len(inShape)
	outShape := make([]int, rank)
	for i, p := range perm {
		outShape[i] = inShape[p]
	}
	out := make([]float64, len(x.Data))
	stridesIn := make([]int, rank)
	stridesIn[rank-1] = 1
	for i := rank - 2; i >= 0; i-- {
		stridesIn[i] = stridesIn[i+1] * inShape[i+1]
	}
	stridesOut := make([]int, rank)
	stridesOut[rank-1] = 1
	for i := rank - 2; i >= 0; i-- {
		stridesOut[i] = stridesOut[i+1] * outShape[i+1]
	}
	for flat := 0; flat < len(x.Data); flat++ {
		rem := flat
		coord := make([]int, rank)
		for d := 0; d < rank; d++ {
			coord[d] = rem / stridesIn[d]
			rem %= stridesIn[d]
		}
		outFlat := 0
		for d := 0; d < rank; d++ {
			outFlat += coord[perm[d]] * stridesOut[d]
		}
		out[outFlat] = x.Data[flat]
	}
	return &Value{Data: out}
}

func concat(op *ir.Op, in []*Value) *Value {
	axis := op.Attrs.Int("axis", 0)
	shape0 := in[0].Shape
	rank := len(shape0)
	outShape := append([]int(nil), shape0...)
	for _, v := range in[1:] {
		outShape[axis] += v.Shape[axis]
	}
	total := 1
	for _, d := range outShape {
		total *= d
	}
	out := make([]float64, total)
	strides := func(s []int) []int {
		st := make([]int, rank)
		st[rank-1] = 1
		for i := rank - 2; i >= 0; i-- {
			st[i] = st[i+1] * s[i+1]
		}
		return st
	}
	outStrides := strides(outShape)
	axisOffset := 0
	for _, v := range in {
		inStrides := strides(v.Shape)
		for flat := 0; flat < len(v.Data); flat++ {
			rem := flat
			coord := make([]int, rank)
			for d := 0; d < rank; d++ {
				coord[d] = rem / inStrides[d]
				rem %= inStrides[d]
			}
			coord[axis] += axisOffset
			outFlat := 0
			for d := 0; d < rank; d++ {
				outFlat += coord[d] * outStrides[d]
			}
			out[outFlat] = v.Data[flat]
		}
		axisOffset += v.Shape[axis]
	}
	return &Value{Data: out}
}
