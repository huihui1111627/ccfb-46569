package compiler_test

import (
	"testing"

	"mushroomcc/internal/compiler"
	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
	"mushroomcc/internal/numeric"
)

// TestAllCPUOnAcceleratorlessDevice: a chip without an NPU must place every
// op on the CPU and produce exactly one segment.
func TestAllCPUOnAcceleratorlessDevice(t *testing.T) {
	g, err := ir.GenerateGraph(ir.DefaultGenParams(5, 10))
	if err != nil {
		t.Fatal(err)
	}
	d := device.GenerateRandom(3)
	// Force an accelerator-less descriptor.
	d.HasAccelerator = false
	d.NPU = nil
	plan, err := compiler.Compile(g, d, compiler.DefaultOptions())
	if err != nil {
		t.Fatal(err)
	}
	for _, dec := range plan.Decisions {
		if dec.Processor != device.ProcCPU {
			t.Fatalf("op %s on %s, want cpu", dec.Name, dec.Processor)
		}
	}
	if len(plan.Segments) != 1 {
		t.Fatalf("got %d segments, want 1", len(plan.Segments))
	}
	if len(plan.Moves) != 0 {
		t.Fatalf("got %d moves, want 0", len(plan.Moves))
	}
}

// TestPlacementLegalityAndMemory across a broad randomized sweep.
func TestPlacementLegalityAndMemory(t *testing.T) {
	for gi := 0; gi < 30; gi++ {
		g, err := ir.GenerateGraph(ir.DefaultGenParams(500+int64(gi)*131, 8))
		if err != nil {
			t.Fatal(err)
		}
		for di := 0; di < 8; di++ {
			d := device.GenerateRandom(900 + int64(di)*97)
			plan, err := compiler.Compile(g, d, compiler.DefaultOptions())
			if err != nil {
				t.Fatalf("graph %d device %s: %v", gi, d.Name, err)
			}
			elig, _ := compiler.CheckEligibility(g, d)
			emap := map[string]compiler.Eligibility{}
			for _, e := range elig {
				emap[e.OpName] = e
			}
			for _, dec := range plan.Decisions {
				op := g.OpByName(dec.Name)
				if dec.Processor == device.ProcNPU {
					if !emap[dec.Name].NPUOK {
						t.Fatalf("illegal NPU placement of %s", dec.Name)
					}
					if ir.PrecisionRank(dec.Precision) < ir.PrecisionRank(op.MinPrecision) {
						t.Fatalf("op %s precision %s below requirement %s",
							dec.Name, dec.Precision, op.MinPrecision)
					}
				}
			}
			for _, s := range plan.Segments {
				if s.PeakBytes > s.MemoryLimit {
					t.Fatalf("segment %d peak %d > limit %d", s.Index, s.PeakBytes, s.MemoryLimit)
				}
			}
			ref, err := numeric.RunReference(g)
			if err != nil {
				t.Fatal(err)
			}
			got, err := numeric.RunOnDevice(g, plan.Placement)
			if err != nil {
				t.Fatal(err)
			}
			diff, err := numeric.MaxAbsDiff(ref, got, g.Outputs)
			if err != nil {
				t.Fatal(err)
			}
			if diff > g.AbsTol {
				t.Fatalf("graph %d device %s: diff %.6f > tol %.6f",
					gi, d.Name, diff, g.AbsTol)
			}
		}
	}
}

// TestBeamMatchesExhaustiveOnTinyGraphs: with a wide enough beam the search
// must return the exact memory-feasible optimum on every small graph.
func TestBeamMatchesExhaustiveOnTinyGraphs(t *testing.T) {
	for gi := 0; gi < 25; gi++ {
		g, err := ir.GenerateGraph(ir.DefaultGenParams(800+int64(gi)*71, 6))
		if err != nil {
			t.Fatal(err)
		}
		for di := 0; di < 6; di++ {
			d := device.GenerateRandom(1200 + int64(di)*53)
			if !d.HasAccelerator {
				continue
			}
			plan, err := compiler.Compile(g, d, compiler.Options{BeamWidth: 64, JitterSeed: 1})
			if err != nil {
				t.Fatal(err)
			}
			elig, _ := compiler.CheckEligibility(g, d)
			opt, _, ok := compiler.ExhaustiveFeasibleSearch(g, d, elig)
			if !ok {
				continue
			}
			if abs(plan.EstimatedUS-opt.TotalUS) > 1e-6 {
				t.Fatalf("graph %d device %s: beam %.4f != optimum %.4f",
					gi, d.Name, plan.EstimatedUS, opt.TotalUS)
			}
		}
	}
}

// TestTightMemoryForcesSplit: a descriptor whose NPU memory is deliberately
// smaller than the graph's largest tensor must still compile without
// exceeding any limit.
func TestTightMemoryForcesSplit(t *testing.T) {
	g, err := ir.GenerateGraph(ir.DefaultGenParams(77, 12))
	if err != nil {
		t.Fatal(err)
	}
	d := device.GenerateRandom(4242)
	d.HasAccelerator = true
	d.MemoryBytes = 256 // tiny NPU budget
	plan, err := compiler.Compile(g, d, compiler.DefaultOptions())
	if err != nil {
		t.Fatalf("tight-memory compile failed: %v", err)
	}
	for _, s := range plan.Segments {
		if s.PeakBytes > s.MemoryLimit {
			t.Fatalf("segment %d peak %d > limit %d", s.Index, s.PeakBytes, s.MemoryLimit)
		}
	}
}

func abs(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}
