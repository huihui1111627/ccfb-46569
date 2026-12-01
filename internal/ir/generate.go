package ir

import (
	"fmt"
)

// GenParams controls random graph generation. Bounds keep tensor sizes
// realistic for memory-limited phones and keep self-tests fast.
type GenParams struct {
	Seed       int64
	NumOps     int // target number of operators
	MaxTensors int // hard cap on live tensors, used to bound memory
	MaxElems   int64
	MaxDim     int
}

// DefaultGenParams gives small, fast graphs suitable for exhaustive tests.
func DefaultGenParams(seed int64, numOps int) GenParams {
	return GenParams{
		Seed:       seed,
		NumOps:     numOps,
		MaxTensors: 64,
		MaxElems:   4096,
		MaxDim:     16,
	}
}

type genBuilder struct {
	g       *Graph
	rng     *Rng
	p       GenParams
	tensors []*Tensor // candidate tensors, newest last
	opCount int
}

// GenerateGraph builds a random but valid operator DAG. Every edge is
// checked through InferShape before being committed, and every tensor stays
// within the configured element budget.
func GenerateGraph(p GenParams) (*Graph, error) {
	b := &genBuilder{
		g: &Graph{
			Name:    fmt.Sprintf("graph_%d", p.Seed),
			Seed:    p.Seed,
			Tensors: map[string]*Tensor{},
			AbsTol:  0.0, // filled in after precision profile is known
		},
		rng: NewRng(p.Seed),
		p:   p,
	}
	// One rank-4 image-like input plus one rank-2 feature input so both
	// convolution and fully-connected subnetworks can be generated.
	imgH := b.rng.IntRange(4, p.MaxDim)
	imgW := b.rng.IntRange(4, p.MaxDim)
	imgC := b.rng.IntRange(1, 4)
	b.addInput("input_image", []int{1, imgC, imgH, imgW})
	feat := b.rng.IntRange(4, p.MaxDim)
	b.addInput("input_feat", []int{1, feat})

	guard := 0
	maxGuard := p.NumOps * 40
	for b.opCount < p.NumOps && guard < maxGuard {
		guard++
		// A failed attempt may have created weight tensors; roll them back
		// so no dangling, un-initializable tensor can ever be referenced later.
		mark := len(b.tensors)
		if err := b.tryAddOp(); err != nil {
			b.rollback(mark)
			continue
		}
		b.opCount++
	}
	if b.opCount == 0 {
		return nil, fmt.Errorf("generator: failed to place any ops (seed %d)", p.Seed)
	}

	// Pick the newest tensor of each rank family as an output; always at
	// least the very last tensor produced.
	last := b.tensors[len(b.tensors)-1]
	b.g.Outputs = []string{last.Name}
	for _, t := range b.tensors {
		if t.Name != last.Name && len(b.g.Outputs) < 3 && b.rng.Bool(0.15) {
			b.g.Outputs = append(b.g.Outputs, t.Name)
		}
	}

	// Tolerance scales with the reduced-precision operators in the chain:
	// int8 quantization injects much more noise than fp16 rounding. Pure
	// fp32 graphs must match the reference essentially exactly.
	fp16Ops, int8Ops := 0, 0
	for _, op := range b.g.Ops {
		switch {
		case op.MinPrecision == Int8:
			int8Ops++
		case op.MinPrecision == Float16:
			fp16Ops++
		}
	}
	b.g.AbsTol = 1e-5 + float64(fp16Ops)*4e-3 + float64(int8Ops)*0.04
	return b.g, nil
}

func (b *genBuilder) addInput(name string, shape []int) *Tensor {
	t := &Tensor{Name: name, Shape: shape, DType: Float32, IsInput: true}
	b.g.Tensors[name] = t
	b.g.Inputs = append(b.g.Inputs, name)
	b.tensors = append(b.tensors, t)
	return t
}

// rollback removes tensors appended after the marked position, from both
// the ordered candidate list and the graph tensor map.
func (b *genBuilder) rollback(mark int) {
	dropped := b.tensors[mark:]
	b.tensors = b.tensors[:mark]
	for _, t := range dropped {
		delete(b.g.Tensors, t.Name)
	}
}

func (b *genBuilder) addTensor(name string, shape []int, weight bool, seed int64) *Tensor {
	// A failed generation attempt may already have consumed this name; pick
	// a unique suffix so a new tensor can never overwrite an existing one.
	unique := name
	for k := 2; ; k++ {
		if _, exists := b.g.Tensors[unique]; !exists {
			break
		}
		unique = fmt.Sprintf("%s_%d", name, k)
	}
	t := &Tensor{
		Name:     unique,
		Shape:    shape,
		DType:    Float32,
		IsWeight: weight,
		InitSeed: seed,
	}
	b.g.Tensors[unique] = t
	b.tensors = append(b.tensors, t)
	return t
}

func (b *genBuilder) pickTensors(rank int, maxElems int64) []*Tensor {
	var out []*Tensor
	for _, t := range b.tensors {
		if len(t.Shape) == rank && t.NumElements() <= maxElems {
			out = append(out, t)
		}
	}
	return out
}

func (b *genBuilder) tryAddOp() error {
	if len(b.g.Tensors) >= b.p.MaxTensors {
		// Still allow shape-only ops that replace a tensor; simplest is to
		// retry until the rng picks a single-input op with no extra tensors.
	}
	kind := b.rng.Pick(opCatalogue)
	opID := b.opCount
	switch kind {
	case "conv2d", "depthwise_conv2d":
		cands := b.pickTensors(4, b.p.MaxElems)
		if len(cands) == 0 {
			return errRetry
		}
		x := cands[b.rng.Intn(len(cands))]
		n, c, h, w := x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3]
		kh := b.rng.IntRange(1, min(3, h))
		kw := b.rng.IntRange(1, min(3, w))
		pad := 0
		if b.rng.Bool(0.4) {
			pad = 1
		}
		stride := 1
		if b.rng.Bool(0.3) {
			stride = 2
		}
		outCh := b.rng.IntRange(1, b.p.MaxDim)
		if kind == "depthwise_conv2d" {
			outCh = c
		}
		ho := (h+2*pad-kh)/stride + 1
		wo := (w+2*pad-kw)/stride + 1
		if ho <= 0 || wo <= 0 || int64(n)*int64(outCh)*int64(ho)*int64(wo) > b.p.MaxElems {
			return errRetry
		}
		var wShape []int
		if kind == "depthwise_conv2d" {
			wShape = []int{c, 1, kh, kw}
		} else {
			wShape = []int{outCh, c, kh, kw}
		}
		weight := b.addTensor(fmt.Sprintf("w_%s_%d", kind, opID), wShape, true, b.nextSeed())
		attrs := Attrs{"stride": stride, "pad": pad}
		bias := b.maybeBias(opID, outCh)
		ins := []string{x.Name, weight.Name}
		if bias != nil {
			ins = append(ins, bias.Name)
		}
		out := b.addTensor(fmt.Sprintf("t_%d", opID), []int{n, outCh, ho, wo}, false, 0)
		return b.commit(kind, opID, ins, []string{out.Name}, attrs)

	case "matmul":
		cands := b.pickTensors(2, b.p.MaxElems)
		if len(cands) == 0 {
			return errRetry
		}
		x := cands[b.rng.Intn(len(cands))]
		m, k := x.Shape[0], x.Shape[1]
		n := b.rng.IntRange(1, b.p.MaxDim)
		if int64(m)*int64(n) > b.p.MaxElems {
			return errRetry
		}
		weight := b.addTensor(fmt.Sprintf("w_matmul_%d", opID), []int{k, n}, true, b.nextSeed())
		bias := b.maybeBias(opID, n)
		ins := []string{x.Name, weight.Name}
		if bias != nil {
			ins = append(ins, bias.Name)
		}
		out := b.addTensor(fmt.Sprintf("t_%d", opID), []int{m, n}, false, 0)
		return b.commit("matmul", opID, ins, []string{out.Name}, nil)

	case "pool2d":
		cands := b.pickTensors(4, b.p.MaxElems)
		if len(cands) == 0 {
			return errRetry
		}
		x := cands[b.rng.Intn(len(cands))]
		if x.Shape[2] < 2 || x.Shape[3] < 2 {
			return errRetry
		}
		k := b.rng.IntRange(2, min(3, x.Shape[2]))
		stride := k
		pad := 0
		ho := (x.Shape[2]+2*pad-k)/stride + 1
		wo := (x.Shape[3]+2*pad-k)/stride + 1
		if ho <= 0 || wo <= 0 {
			return errRetry
		}
		attrs := Attrs{"kernel": k, "stride": stride, "pad": pad}
		out := b.addTensor(fmt.Sprintf("t_%d", opID), []int{x.Shape[0], x.Shape[1], ho, wo}, false, 0)
		return b.commit("pool2d", opID, []string{x.Name}, []string{out.Name}, attrs)

	case "relu", "sigmoid", "tanh", "softmax":
		cands := b.allTensors()
		if len(cands) == 0 {
			return errRetry
		}
		x := cands[b.rng.Intn(len(cands))]
		out := b.addTensor(fmt.Sprintf("t_%d", opID), x.Shape, false, 0)
		return b.commit(kind, opID, []string{x.Name}, []string{out.Name}, nil)

	case "add", "mul":
		cands := b.allTensors()
		if len(cands) < 1 {
			return errRetry
		}
		x := cands[b.rng.Intn(len(cands))]
		var same []*Tensor
		for _, t := range cands {
			if sameShape(t.Shape, x.Shape) && t.Name != x.Name {
				same = append(same, t)
			}
		}
		if len(same) == 0 {
			return errRetry
		}
		y := same[b.rng.Intn(len(same))]
		out := b.addTensor(fmt.Sprintf("t_%d", opID), x.Shape, false, 0)
		return b.commit(kind, opID, []string{x.Name, y.Name}, []string{out.Name}, nil)

	case "batchnorm":
		cands := b.pickTensors(4, b.p.MaxElems)
		if len(cands) == 0 {
			return errRetry
		}
		x := cands[b.rng.Intn(len(cands))]
		c := x.Shape[1]
		scale := b.addTensor(fmt.Sprintf("bn_scale_%d", opID), []int{c}, true, b.nextSeed())
		offset := b.addTensor(fmt.Sprintf("bn_offset_%d", opID), []int{c}, true, b.nextSeed())
		mean := b.addTensor(fmt.Sprintf("bn_mean_%d", opID), []int{c}, true, b.nextSeed())
		variance := b.addTensor(fmt.Sprintf("bn_var_%d", opID), []int{c}, true, b.nextSeed())
		// A variance must be strictly positive; sqrt of a negative random
		// value would otherwise inject NaNs into every downstream op.
		variance.InitDist = DistPositive
		ins := []string{x.Name, scale.Name, offset.Name, mean.Name, variance.Name}
		out := b.addTensor(fmt.Sprintf("t_%d", opID), x.Shape, false, 0)
		return b.commit("batchnorm", opID, ins, []string{out.Name}, Attrs{"eps": 1e-3})

	case "reshape":
		cands := b.allTensors()
		if len(cands) == 0 {
			return errRetry
		}
		x := cands[b.rng.Intn(len(cands))]
		elems := int(x.NumElements())
		d1 := b.rng.IntRange(1, elems)
		if elems%d1 != 0 {
			return errRetry
		}
		target := []int{d1, elems / d1}
		out := b.addTensor(fmt.Sprintf("t_%d", opID), target, false, 0)
		return b.commit("reshape", opID, []string{x.Name}, []string{out.Name}, Attrs{"shape": target})

	case "transpose":
		cands := b.allTensors()
		if len(cands) == 0 {
			return errRetry
		}
		x := cands[b.rng.Intn(len(cands))]
		rank := len(x.Shape)
		perm := make([]int, rank)
		for i := range perm {
			perm[i] = i
		}
		// One random swap keeps the permutation valid.
		i := b.rng.Intn(rank)
		j := b.rng.Intn(rank)
		perm[i], perm[j] = perm[j], perm[i]
		target := make([]int, rank)
		for d, p := range perm {
			target[d] = x.Shape[p]
		}
		out := b.addTensor(fmt.Sprintf("t_%d", opID), target, false, 0)
		return b.commit("transpose", opID, []string{x.Name}, []string{out.Name}, Attrs{"perm": perm})

	case "concat":
		cands := b.allTensors()
		if len(cands) < 2 {
			return errRetry
		}
		x := cands[b.rng.Intn(len(cands))]
		axis := b.rng.Intn(len(x.Shape))
		var mates []*Tensor
		for _, t := range cands {
			if len(t.Shape) != len(x.Shape) || t.Name == x.Name {
				continue
			}
			ok := true
			for d := range x.Shape {
				if d != axis && t.Shape[d] != x.Shape[d] {
					ok = false
					break
				}
			}
			if ok {
				mates = append(mates, t)
			}
		}
		if len(mates) == 0 {
			return errRetry
		}
		y := mates[b.rng.Intn(len(mates))]
		target := append([]int(nil), x.Shape...)
		target[axis] += y.Shape[axis]
		if prod(target) > b.p.MaxElems {
			return errRetry
		}
		out := b.addTensor(fmt.Sprintf("t_%d", opID), target, false, 0)
		return b.commit("concat", opID, []string{x.Name, y.Name}, []string{out.Name}, Attrs{"axis": axis})

	default:
		return errRetry
	}
}

var errRetry = fmt.Errorf("retry op generation")

// opCatalogue weights operator selection: compute-heavy ops appear more
// often because they are the interesting deployment decisions.
var opCatalogue = []string{
	"conv2d", "conv2d", "depthwise_conv2d",
	"matmul", "matmul",
	"relu", "sigmoid", "tanh", "softmax",
	"add", "mul", "pool2d", "batchnorm",
	"reshape", "transpose", "concat",
}

func (b *genBuilder) allTensors() []*Tensor {
	out := make([]*Tensor, 0, len(b.tensors))
	for _, t := range b.tensors {
		if t.NumElements() <= b.p.MaxElems {
			out = append(out, t)
		}
	}
	return out
}

func (b *genBuilder) maybeBias(opID, dim int) *Tensor {
	if !b.rng.Bool(0.6) {
		return nil
	}
	return b.addTensor(fmt.Sprintf("b_%d", opID), []int{dim}, true, b.nextSeed())
}

func (b *genBuilder) nextSeed() int64 {
	return int64(b.rng.Uint64()>>1) ^ (b.g.Seed << 13)
}

func (b *genBuilder) commit(opType string, opID int, ins, outs []string, attrs Attrs) error {
	inShapes := make([][]int, len(ins))
	for i, name := range ins {
		inShapes[i] = b.g.Tensors[name].Shape
	}
	got, err := InferShape(opType, attrs, inShapes)
	if err != nil {
		return err
	}
	want := b.g.Tensors[outs[0]].Shape
	if !sameShape(got, want) {
		return fmt.Errorf("generator: shape inference mismatch for %s: got %v want %v", opType, got, want)
	}
	op := &Op{
		Name:         fmt.Sprintf("op_%d_%s", opID, opType),
		Type:         opType,
		Inputs:       ins,
		Outputs:      outs,
		Attrs:        attrs,
		MinPrecision: b.pickPrecision(opType),
	}
	for _, name := range outs {
		b.g.Tensors[name].Producer = op.Name
	}
	b.g.Ops = append(b.g.Ops, op)
	return nil
}

// pickPrecision assigns per-operator precision requirements. Normalization
// and the final softmax demand fp32; everything else may tolerate fp16, and
// cheap mobile kernels sometimes accept int8.
func (b *genBuilder) pickPrecision(opType string) DType {
	switch opType {
	case "batchnorm", "softmax":
		return Float32
	case "reshape", "transpose", "concat":
		return Float16
	default:
		r := b.rng.Float64()
		switch {
		case r < 0.55:
			return Float32
		case r < 0.9:
			return Float16
		default:
			return Int8
		}
	}
}

func prod(s []int) int64 {
	n := int64(1)
	for _, d := range s {
		n *= int64(d)
	}
	return n
}
