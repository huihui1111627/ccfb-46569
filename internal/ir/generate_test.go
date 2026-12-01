package ir

import (
	"testing"
)

// TestGenerateIsDeterministic: the same seed must produce a bit-identical
// graph, which the whole self-test harness relies on.
func TestGenerateIsDeterministic(t *testing.T) {
	g1, err := GenerateGraph(DefaultGenParams(99, 14))
	if err != nil {
		t.Fatal(err)
	}
	g2, err := GenerateGraph(DefaultGenParams(99, 14))
	if err != nil {
		t.Fatal(err)
	}
	if len(g1.Ops) != len(g2.Ops) || len(g1.Tensors) != len(g2.Tensors) {
		t.Fatal("generated graph sizes differ for the same seed")
	}
	for i, op := range g1.Ops {
		if op.Name != g2.Ops[i].Name || op.Type != g2.Ops[i].Type ||
			op.MinPrecision != g2.Ops[i].MinPrecision {
			t.Fatalf("op %d differs across runs for the same seed", i)
		}
	}
	for name, ts := range g1.Tensors {
		ts2, ok := g2.Tensors[name]
		if !ok || ts.InitSeed != ts2.InitSeed {
			t.Fatalf("tensor %s differs across runs", name)
		}
	}
}

// TestGenerateManySeeds: every generated graph across a wide seed range must
// be self-consistent and pass full validation.
func TestGenerateManySeeds(t *testing.T) {
	for seed := int64(1); seed <= 200; seed++ {
		for _, ops := range []int{4, 8, 24} {
			g, err := GenerateGraph(DefaultGenParams(seed, ops))
			if err != nil {
				t.Fatalf("seed %d ops %d: %v", seed, ops, err)
			}
			if err := g.Validate(); err != nil {
				t.Fatalf("seed %d ops %d invalid: %v", seed, ops, err)
			}
			// No tensor name may be reused for two distinct tensors.
			seen := map[string]bool{}
			for name := range g.Tensors {
				if seen[name] {
					t.Fatalf("seed %d: duplicate tensor name %s", seed, name)
				}
				seen[name] = true
			}
		}
	}
}
