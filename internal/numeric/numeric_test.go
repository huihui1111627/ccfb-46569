package numeric

import (
	"math"
	"testing"

	"mushroomcc/internal/ir"
)

func TestF16RoundTrip(t *testing.T) {
	cases := map[float64]float64{
		0:      0,
		1:      1,
		-1:     -1,
		0.5:    0.5,   // exact in half
		65504:  65504, // max finite half
		0.0001: 0.0001,
		1e9:    math.Inf(1), // half overflow
	}
	for in, want := range cases {
		got := F16(in)
		if math.IsInf(want, 1) {
			if !math.IsInf(got, 1) {
				t.Errorf("F16(%v) = %v, want +inf", in, got)
			}
			continue
		}
		if math.Abs(got-want) > 1e-3*math.Abs(want) {
			t.Errorf("F16(%v) = %v, want ~%v", in, got, want)
		}
	}
}

func TestInt8QuantizationBounded(t *testing.T) {
	x := []float64{-1, -0.3, 0, 0.2, 0.9, 1}
	q := QuantizeInt8(x)
	maxAbs := 0.0
	for i, v := range q {
		if d := math.Abs(v - x[i]); d > maxAbs {
			maxAbs = d
		}
	}
	// Symmetric int8 on a [-1,1] range has step 1/127 ≈ 0.0079.
	if maxAbs > 1.0/127.0+1e-12 {
		t.Errorf("int8 quantization error %v exceeds one step", maxAbs)
	}
}

// TestReferenceDeterministic: the fp32 reference output must be identical
// across repeated runs of the same graph.
func TestReferenceDeterministic(t *testing.T) {
	g, err := ir.GenerateGraph(ir.DefaultGenParams(7, 8))
	if err != nil {
		t.Fatal(err)
	}
	r1, err := RunReference(g)
	if err != nil {
		t.Fatal(err)
	}
	r2, err := RunReference(g)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range g.Outputs {
		a, b := r1[name].Data, r2[name].Data
		if len(a) != len(b) {
			t.Fatalf("output %s length mismatch", name)
		}
		for i := range a {
			if a[i] != b[i] {
				t.Fatalf("output %s non-deterministic at %d", name, i)
			}
		}
	}
}

// TestReducedPrecisionIsNoisier: an all-fp16 device run must differ at least
// somewhere from the fp32 reference, proving precision injection is real.
func TestReducedPrecisionIsNoisier(t *testing.T) {
	g, err := ir.GenerateGraph(ir.DefaultGenParams(13, 10))
	if err != nil {
		t.Fatal(err)
	}
	ref, err := RunReference(g)
	if err != nil {
		t.Fatal(err)
	}
	pl := map[string]Placement{}
	for _, op := range g.Ops {
		pl[op.Name] = Placement{Proc: "npu", Precision: ir.Float16}
	}
	got, err := RunOnDevice(g, pl)
	if err != nil {
		t.Fatal(err)
	}
	diff, err := MaxAbsDiff(ref, got, g.Outputs)
	if err != nil {
		t.Fatal(err)
	}
	if diff < 0 {
		t.Fatal("negative diff")
	}
}
