package ir

import (
	"encoding/json"
	"fmt"
	"os"
)

// Validate checks structural integrity: unique names, every edge resolves,
// producers precede consumers, and stored shapes match shape inference.
func (g *Graph) Validate() error {
	seenOps := map[string]bool{}
	seenTensors := map[string]bool{}
	for name, t := range g.Tensors {
		if name != t.Name {
			return fmt.Errorf("validate: tensor map key %q != name %q", name, t.Name)
		}
		if seenTensors[name] {
			return fmt.Errorf("validate: duplicate tensor %q", name)
		}
		seenTensors[name] = true
		for _, d := range t.Shape {
			if d <= 0 {
				return fmt.Errorf("validate: tensor %q has non-positive dim", name)
			}
		}
	}
	for _, in := range g.Inputs {
		t, ok := g.Tensors[in]
		if !ok {
			return fmt.Errorf("validate: input %q missing", in)
		}
		if !t.IsInput || t.Producer != "" {
			return fmt.Errorf("validate: %q is not a free graph input", in)
		}
	}
	for _, op := range g.Ops {
		if seenOps[op.Name] {
			return fmt.Errorf("validate: duplicate op %q", op.Name)
		}
		seenOps[op.Name] = true
		if PrecisionRank(op.MinPrecision) == 0 {
			return fmt.Errorf("validate: op %q has bad precision %q", op.Name, op.MinPrecision)
		}
		inShapes := make([][]int, len(op.Inputs))
		for i, in := range op.Inputs {
			t, ok := g.Tensors[in]
			if !ok {
				return fmt.Errorf("validate: op %q input %q missing", op.Name, in)
			}
			inShapes[i] = t.Shape
		}
		got, err := InferShape(op.Type, op.Attrs, inShapes)
		if err != nil {
			return fmt.Errorf("validate: op %q: %w", op.Name, err)
		}
		if len(op.Outputs) != 1 {
			return fmt.Errorf("validate: op %q must have exactly one output", op.Name)
		}
		out, ok := g.Tensors[op.Outputs[0]]
		if !ok {
			return fmt.Errorf("validate: op %q output %q missing", op.Name, op.Outputs[0])
		}
		if !sameShape(got, out.Shape) {
			return fmt.Errorf("validate: op %q output shape %v != inferred %v", op.Name, out.Shape, got)
		}
		if out.Producer != op.Name {
			return fmt.Errorf("validate: tensor %q producer mismatch", out.Name)
		}
	}
	// Topological order check (panics on cycle).
	_ = g.TopoOrder()
	for _, name := range g.Outputs {
		if _, ok := g.Tensors[name]; !ok {
			return fmt.Errorf("validate: output %q missing", name)
		}
	}
	if g.AbsTol < 0 {
		return fmt.Errorf("validate: negative abs_tol")
	}
	return nil
}

// LoadGraph parses a model JSON file.
func LoadGraph(path string) (*Graph, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	g := &Graph{}
	if err := json.Unmarshal(data, g); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	if err := g.Validate(); err != nil {
		return nil, err
	}
	return g, nil
}

// Save writes the graph as pretty JSON.
func (g *Graph) Save(path string) error {
	data, err := json.MarshalIndent(g, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}
