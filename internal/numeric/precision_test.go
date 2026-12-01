package numeric

import (
	"testing"

	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
)

// TestPrecisionNoiseIsObservableEndToEnd: an int8-only accelerator path must
// produce a measurably different result from the fp32 reference, proving that
// the precision chosen by placement actually changes the computed output.
func TestPrecisionNoiseIsObservableEndToEnd(t *testing.T) {
	g, err := ir.GenerateGraph(ir.DefaultGenParams(31, 10))
	if err != nil {
		t.Fatal(err)
	}
	// Build an all-int8 placement: every op stores its output at int8.
	pl := map[string]Placement{}
	for _, op := range g.Ops {
		pl[op.Name] = Placement{Proc: device.ProcNPU, Precision: ir.Int8}
	}
	ref, err := RunReference(g)
	if err != nil {
		t.Fatal(err)
	}
	got, err := RunOnDevice(g, pl)
	if err != nil {
		t.Fatal(err)
	}
	diff, err := MaxAbsDiff(ref, got, g.Outputs)
	if err != nil {
		t.Fatalf("numeric failure (NaN/Inf): %v", err)
	}
	if diff <= 0 {
		t.Fatal("int8 pipeline produced identical output to fp32 reference; precision not modeled")
	}
}

// TestFP16NoiseSmallerThanInt8: for the same graph, fp16 error must be no
// larger than int8 error, confirming the precision ordering is meaningful.
func TestFP16NoiseSmallerThanInt8(t *testing.T) {
	g, err := ir.GenerateGraph(ir.DefaultGenParams(57, 12))
	if err != nil {
		t.Fatal(err)
	}
	ref, err := RunReference(g)
	if err != nil {
		t.Fatal(err)
	}
	run := func(prec ir.DType) float64 {
		pl := map[string]Placement{}
		for _, op := range g.Ops {
			pl[op.Name] = Placement{Proc: device.ProcNPU, Precision: prec}
		}
		got, err := RunOnDevice(g, pl)
		if err != nil {
			t.Fatal(err)
		}
		d, err := MaxAbsDiff(ref, got, g.Outputs)
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	fp16Diff := run(ir.Float16)
	int8Diff := run(ir.Int8)
	if int8Diff < fp16Diff {
		t.Fatalf("int8 diff %.6f smaller than fp16 diff %.6f", int8Diff, fp16Diff)
	}
}
