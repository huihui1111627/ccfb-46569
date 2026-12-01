package compiler_test

import (
	"testing"

	"mushroomcc/internal/compiler"
	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
)

// TestPrecisionRequirementForcesFallback (requirement 3): when the
// accelerator only supports an operator at weaker precision than the op
// requires, that op must be placed on the CPU regardless of NPU speed.
func TestPrecisionRequirementForcesFallback(t *testing.T) {
	g, err := ir.GenerateGraph(ir.DefaultGenParams(91, 10))
	if err != nil {
		t.Fatal(err)
	}
	// Hand-built descriptor: NPU supports every op but only at int8/fp16.
	d := &device.Device{
		Name: "weak-npu", Vendor: "test", HasAccelerator: true,
		MemoryBytes: 64 * 1024 * 1024, HostMemoryBytes: 64 * 1024 * 1024,
		NPU:      &device.NPUCap{Name: "weak", SupportedOps: map[string][]ir.DType{}},
		TimingUS: map[string]device.OpTiming{},
		Link:     device.Bandwidth{HostToNPU: 5000, NPUToHost: 5000},
	}
	for _, op := range ir.SupportedOps {
		d.NPU.SupportedOps[op] = []ir.DType{ir.Int8, ir.Float16}
		// Make the NPU vastly faster so speed alone would always pick it.
		d.TimingUS[op] = device.OpTiming{
			CPU: device.TimeModel{FixedUS: 1000, PerElemUS: 1, PerMACUS: 1},
			NPU: device.TimeModel{FixedUS: 1, PerElemUS: 0.001, PerMACUS: 0.001},
		}
	}
	if err := d.Validate(); err != nil {
		t.Fatal(err)
	}
	plan, err := compiler.Compile(g, d, compiler.DefaultOptions())
	if err != nil {
		t.Fatal(err)
	}
	for _, dec := range plan.Decisions {
		op := g.OpByName(dec.Name)
		if ir.PrecisionRank(op.MinPrecision) >= ir.PrecisionRank(ir.Float32) {
			if dec.Processor != device.ProcCPU {
				t.Fatalf("fp32-required op %s placed on %s at %s, want CPU",
					dec.Name, dec.Processor, dec.Precision)
			}
		}
	}
}
