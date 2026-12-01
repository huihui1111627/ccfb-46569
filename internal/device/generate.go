package device

import (
	"fmt"

	"mushroomcc/internal/ir"
)

// GenerateRandom creates a random but internally consistent chip descriptor
// from a seed. It deliberately spans the whole market spectrum: some chips
// have no accelerator, some only support fp16, some have tight NPU memory
// that forces segmentation, and link bandwidth varies by an order of
// magnitude. It lives in this package so new descriptors can be generated
// without depending on the test harness.
func GenerateRandom(seed int64) *Device {
	rng := ir.NewRng(seed)
	d := &Device{
		Name:            fmt.Sprintf("phone_%04d", seed%10000),
		Vendor:          []string{"Lumen", "Aurora", "Banyan", "Cobalt", "Delta"}[rng.Intn(5)],
		TimingUS:        map[string]OpTiming{},
		HostMemoryBytes: int64(rng.IntRange(1, 4)) * 1024 * 1024,
		HasAccelerator:  rng.Bool(0.82),
	}
	if d.HasAccelerator {
		d.NPU = &NPUCap{
			Name:         fmt.Sprintf("npu_%04x", rng.Intn(1<<16)),
			SupportedOps: map[string][]ir.DType{},
		}
		d.MemoryBytes = pickNPUMemory(rng)
		d.Link = Bandwidth{
			HostToNPU: float64(rng.IntRange(500, 20000)),
			NPUToHost: float64(rng.IntRange(500, 20000)),
		}
	} else {
		// MemoryBytes still has to be positive to pass validation; it is
		// never consulted without an accelerator.
		d.MemoryBytes = d.HostMemoryBytes
	}

	precisionProfiles := [][]ir.DType{
		{ir.Float16},
		{ir.Int8, ir.Float16},
		{ir.Float32, ir.Float16},
		{ir.Int8, ir.Float16, ir.Float32},
	}
	for _, op := range ir.SupportedOps {
		cpu := TimeModel{
			FixedUS:   float64(rng.IntRange(2, 40)),
			PerElemUS: round3(rng.FloatRange(0.02, 0.25)),
			PerMACUS:  round3(rng.FloatRange(0.01, 0.08)),
		}
		t := OpTiming{CPU: cpu}
		if d.HasAccelerator && rng.Bool(0.65) {
			// Accelerators shine on dense compute: lower per-element and
			// per-MAC cost, but a higher fixed launch overhead.
			t.NPU = TimeModel{
				FixedUS:   float64(rng.IntRange(20, 120)),
				PerElemUS: round3(rng.FloatRange(0.002, 0.06)),
				PerMACUS:  round3(rng.FloatRange(0.001, 0.02)),
			}
			d.NPU.SupportedOps[op] = precisionProfiles[rng.Intn(len(precisionProfiles))]
		}
		d.TimingUS[op] = t
	}
	return d
}

func pickNPUMemory(rng *ir.Rng) int64 {
	switch rng.Intn(3) {
	case 0: // tight: forces memory splits on most non-trivial graphs
		return int64(rng.IntRange(2, 8)) * 1024
	case 1: // medium
		return int64(rng.IntRange(16, 64)) * 1024
	default: // roomy
		return int64(rng.IntRange(128, 1024)) * 1024
	}
}

func round3(x float64) float64 {
	return float64(int64(x*1000+0.5)) / 1000
}
