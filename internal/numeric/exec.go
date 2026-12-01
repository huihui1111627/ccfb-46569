package numeric

import (
	"fmt"
	"math"

	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
)

// GenTensor fills a tensor deterministically from a seed. Inputs use the
// graph seed mixed with the tensor name; initializers use their own stored
// seed. Values stay in [-1, 1) (weights slightly narrower) so repeated
// layers cannot explode into values where fp16 noise dominates the signal.
func GenTensor(t *ir.Tensor, graphSeed int64) *Value {
	seed := t.InitSeed
	if t.IsInput {
		seed = graphSeed ^ mixStr(t.Name)
	}
	rng := ir.NewRng(seed)
	data := make([]float64, t.NumElements())
	for i := range data {
		switch t.InitDist {
		case ir.DistPositive:
			// Small positive values; a minimum floor keeps 1/sqrt stable.
			data[i] = 0.05 + rng.Float64()*0.95
		default:
			if t.IsWeight {
				data[i] = rng.FloatRange(-0.5, 0.5)
			} else {
				data[i] = rng.FloatRange(-1, 1)
			}
		}
	}
	return &Value{DType: ir.Float32, Shape: append([]int(nil), t.Shape...), Data: data}
}

func mixStr(s string) int64 {
	h := uint64(1469598103934665603)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return int64(h)
}

// RunReference executes the whole graph in fp32 with no accelerator
// precision loss. Its outputs are the ground truth every on-device run is
// compared against.
func RunReference(g *ir.Graph) (map[string]*Value, error) {
	env := initEnv(g)
	for _, op := range g.Ops {
		if err := checkInputs(g, op, env); err != nil {
			return nil, err
		}
		ins := gather(op, env)
		raw := Kernel(op, ins)
		// Reference stores everything at binary32, the model's logical dtype.
		out := castTensor(&Value{DType: ir.Float32, Data: raw.Data})
		out.Shape = raw.Shape
		for _, name := range op.Outputs {
			env[name] = out
		}
	}
	return env, nil
}

// Placement maps each op name to its execution decision.
type Placement struct {
	Proc      device.Processor `json:"proc"`
	Precision ir.DType         `json:"precision"`
}

// RunOnDevice replays a compiled plan on the simulated device. Each
// operator's output is cast to the precision of its assigned processor, so
// fp16/int8-capable accelerators produce measurably noisier results and the
// end-to-end tolerance check is meaningful.
func RunOnDevice(g *ir.Graph, placements map[string]Placement) (map[string]*Value, error) {
	env := initEnv(g)
	for _, op := range g.Ops {
		if err := checkInputs(g, op, env); err != nil {
			return nil, err
		}
		pl, ok := placements[op.Name]
		if !ok {
			return nil, fmt.Errorf("executor: op %q has no placement", op.Name)
		}
		ins := gather(op, env)
		raw := Kernel(op, ins)
		out := castTensor(&Value{DType: pl.Precision, Data: raw.Data})
		out.Shape = raw.Shape
		for _, name := range op.Outputs {
			env[name] = out
		}
	}
	return env, nil
}

// initEnv preloads every externally supplied tensor: graph inputs and
// initializer weights/biases, each deterministically generated from its seed.
func initEnv(g *ir.Graph) map[string]*Value {
	env := map[string]*Value{}
	for name, t := range g.Tensors {
		if t.IsInput || t.IsWeight {
			env[name] = GenTensor(t, g.Seed)
		}
	}
	return env
}

func checkInputs(g *ir.Graph, op *ir.Op, env map[string]*Value) error {
	for _, in := range op.Inputs {
		t, ok := g.Tensors[in]
		if !ok {
			return fmt.Errorf("op %q: unknown input %q", op.Name, in)
		}
		if t.IsWeight || t.IsInput || t.Producer != "" {
			if _, ready := env[in]; !ready {
				return fmt.Errorf("op %q: input %q not computed", op.Name, in)
			}
		}
	}
	return nil
}

func gather(op *ir.Op, env map[string]*Value) []*Value {
	ins := make([]*Value, len(op.Inputs))
	for i, name := range op.Inputs {
		ins[i] = env[name]
	}
	return ins
}

// MaxAbsDiff compares a set of named output tensors against a reference run.
func MaxAbsDiff(ref, got map[string]*Value, outputs []string) (float64, error) {
	maxDiff := 0.0
	for _, name := range outputs {
		r, ok1 := ref[name]
		g, ok2 := got[name]
		if !ok1 || !ok2 {
			return 0, fmt.Errorf("missing output %q", name)
		}
		if len(r.Data) != len(g.Data) {
			return 0, fmt.Errorf("output %q length mismatch", name)
		}
		for i := range r.Data {
			if math.IsNaN(r.Data[i]) || math.IsNaN(g.Data[i]) {
				return 0, fmt.Errorf("output %q contains NaN at index %d", name, i)
			}
			if math.IsInf(r.Data[i], 0) || math.IsInf(g.Data[i], 0) {
				return 0, fmt.Errorf("output %q contains Inf at index %d", name, i)
			}
			d := abs(r.Data[i] - g.Data[i])
			if d > maxDiff {
				maxDiff = d
			}
		}
	}
	return maxDiff, nil
}

func abs(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}
