// Package ir defines the operator-level computation graph used by the
// on-device deployment compiler. A graph is a DAG of operators connected by
// named tensors. Everything is serializable to JSON so that models and
// generated test cases can be inspected by hand.
package ir

import "fmt"

// DType is the logical element type of a tensor. Lower precision values
// encode weaker numeric accuracy; this ordering is used when checking
// whether an accelerator can satisfy an operator's precision requirement.
type DType string

const (
	Float32 DType = "fp32"
	Float16 DType = "fp16"
	Int8    DType = "int8"
)

// PrecisionRank returns larger values for more precise types. A device can
// satisfy a requirement when its compute precision rank is >= the required
// precision rank.
func PrecisionRank(d DType) int {
	switch d {
	case Int8:
		return 1
	case Float16:
		return 2
	case Float32:
		return 3
	default:
		return 0
	}
}

// ByteSize is the storage occupied by one element of the given type.
func (d DType) ByteSize() int {
	switch d {
	case Float32:
		return 4
	case Float16:
		return 2
	case Int8:
		return 1
	default:
		panic(fmt.Sprintf("ir: unknown dtype %q", d))
	}
}

// Attrs carries operator-specific parameters. Values are plain JSON types
// (float64, int, []any, map[string]any) after unmarshaling; accessors below
// perform the needed conversions and apply defaults.
type Attrs map[string]any

func (a Attrs) Int(key string, def int) int {
	v, ok := a[key]
	if !ok {
		return def
	}
	switch n := v.(type) {
	case float64:
		return int(n)
	case int:
		return n
	}
	return def
}

func (a Attrs) Float(key string, def float64) float64 {
	v, ok := a[key]
	if !ok {
		return def
	}
	if n, ok := v.(float64); ok {
		return n
	}
	return def
}

// Ints reads an integer array attribute, returning def when absent.
func (a Attrs) Ints(key string, def []int) []int {
	v, ok := a[key]
	if !ok {
		return def
	}
	raw, ok := v.([]any)
	if !ok {
		return def
	}
	out := make([]int, len(raw))
	for i, e := range raw {
		if n, ok := e.(float64); ok {
			out[i] = int(n)
		}
	}
	return out
}

// Tensor is an edge of the graph. A tensor is produced by exactly one
// operator (Producer == "" denotes a graph input) and may be consumed by
// several operators. Initializers (weights/biases) carry a deterministic
// seed instead of raw values so model files stay compact.
type Tensor struct {
	Name     string `json:"name"`
	Shape    []int  `json:"shape"`
	DType    DType  `json:"dtype"`
	Producer string `json:"producer,omitempty"`
	InitSeed int64  `json:"init_seed,omitempty"`
	IsInput  bool   `json:"is_input,omitempty"`
	IsWeight bool   `json:"is_weight,omitempty"`
	// InitDist selects the initializer value distribution. "" is a symmetric
	// range; "positive" is strictly positive (used for batchnorm variance).
	InitDist string `json:"init_dist,omitempty"`
}

// Initializer distribution tags.
const (
	DistSymmetric = ""
	DistPositive  = "positive"
)

// NumElements returns the total number of elements in the tensor.
func (t *Tensor) NumElements() int64 {
	n := int64(1)
	for _, d := range t.Shape {
		n *= int64(d)
	}
	return n
}

// Bytes is the memory needed to hold the tensor at its declared dtype.
func (t *Tensor) NumBytes() int64 {
	return t.NumElements() * int64(t.DType.ByteSize())
}

// Op is a node of the computation graph.
type Op struct {
	Name    string   `json:"name"`
	Type    string   `json:"type"`
	Inputs  []string `json:"inputs"`
	Outputs []string `json:"outputs"`
	Attrs   Attrs    `json:"attrs,omitempty"`
	// MinPrecision is the minimum compute precision this operator requires.
	// Accelerators whose compute precision is weaker must not run it.
	MinPrecision DType `json:"min_precision"`
}

// Graph is an operator DAG plus metadata. Outputs must reference tensors
// produced inside the graph (or graph inputs).
type Graph struct {
	Name    string             `json:"name"`
	Seed    int64              `json:"seed"`
	Inputs  []string           `json:"inputs"`
	Outputs []string           `json:"outputs"`
	Tensors map[string]*Tensor `json:"tensors"`
	Ops     []*Op              `json:"ops"`
	// AbsTol is the end-to-end tolerance applied when comparing an on-device
	// result against the fp32 reference implementation.
	AbsTol float64 `json:"abs_tol"`
}

// FindOp returns the operator producing the given tensor, or nil for graph
// inputs / unknown tensors.
func (g *Graph) FindOp(tensorName string) *Op {
	if t, ok := g.Tensors[tensorName]; ok && t.Producer != "" {
		for _, op := range g.Ops {
			if op.Name == t.Producer {
				return op
			}
		}
	}
	return nil
}

// OpByName returns the operator with the given name, or nil if absent.
func (g *Graph) OpByName(name string) *Op {
	for _, op := range g.Ops {
		if op.Name == name {
			return op
		}
	}
	return nil
}

// TopoOrder returns operator names in a topological order (producers before
// consumers). It panics if the graph contains a cycle.
func (g *Graph) TopoOrder() []string {
	indeg := make(map[string]int, len(g.Ops))
	consumers := make(map[string][]string)
	for _, op := range g.Ops {
		indeg[op.Name] = 0
	}
	for _, op := range g.Ops {
		seenPred := map[string]bool{}
		for _, in := range op.Inputs {
			if p := g.FindOp(in); p != nil && !seenPred[p.Name] {
				indeg[op.Name]++
				consumers[p.Name] = append(consumers[p.Name], op.Name)
				seenPred[p.Name] = true
			}
		}
	}
	// Stable order: process zero-indegree ops in their declaration order.
	queue := make([]string, 0, len(g.Ops))
	for _, op := range g.Ops {
		if indeg[op.Name] == 0 {
			queue = append(queue, op.Name)
		}
	}
	order := make([]string, 0, len(g.Ops))
	for len(queue) > 0 {
		name := queue[0]
		queue = queue[1:]
		order = append(order, name)
		for _, c := range consumers[name] {
			indeg[c]--
			if indeg[c] == 0 {
				queue = append(queue, c)
			}
		}
	}
	if len(order) != len(g.Ops) {
		panic(fmt.Sprintf("ir: graph %q contains a cycle", g.Name))
	}
	return order
}

// Consumers maps each tensor name to the operator names that read it.
func (g *Graph) Consumers() map[string][]string {
	out := make(map[string][]string)
	for _, op := range g.Ops {
		for _, in := range op.Inputs {
			out[in] = append(out[in], op.Name)
		}
	}
	return out
}
