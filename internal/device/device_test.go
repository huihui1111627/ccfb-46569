package device

import (
	"testing"

	"mushroomcc/internal/ir"
)

func TestGeneratedDescriptorsValidate(t *testing.T) {
	for seed := int64(1); seed <= 100; seed++ {
		d := GenerateRandom(seed)
		if err := d.Validate(); err != nil {
			t.Fatalf("seed %d device %s invalid: %v", seed, d.Name, err)
		}
	}
}

func TestNPUCapabilityPrecisionGate(t *testing.T) {
	d := GenerateRandom(5)
	if !d.HasAccelerator {
		d = GenerateRandom(6)
	}
	// An fp32-requiring op can never be accepted by an int8-only entry.
	for op, dtypes := range d.NPU.SupportedOps {
		onlyWeak := true
		for _, dt := range dtypes {
			if ir.PrecisionRank(dt) >= ir.PrecisionRank(ir.Float32) {
				onlyWeak = false
			}
		}
		if onlyWeak {
			if _, ok := d.NPUCapability(op, ir.Float32); ok {
				t.Fatalf("op %s accepted below its fp32 requirement", op)
			}
		}
	}
}

func TestMemoryLimitsAndBandwidth(t *testing.T) {
	d := GenerateRandom(9)
	if d.MemoryLimit(ProcNPU) != d.MemoryBytes {
		t.Fatal("npu memory limit mismatch")
	}
	if d.MemoryLimit(ProcCPU) != d.HostMemoryBytes {
		t.Fatal("host memory limit mismatch")
	}
	if d.HasAccelerator {
		if got := d.TransferUS(1_000_000, true); got <= 0 {
			t.Fatal("non-positive transfer time")
		}
	}
}
