// Package device describes target phone chipsets. Every chip-specific fact
// lives in a JSON descriptor: which operators the neural accelerator runs,
// at which precisions, how much memory each domain has and how long each
// operator takes. Adding a new phone model therefore means dropping in one
// new JSON file — no compiler code changes.
package device

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"mushroomcc/internal/ir"
)

// Processor identifies an execution domain.
type Processor string

const (
	ProcCPU Processor = "cpu"
	ProcNPU Processor = "npu"
)

// TimeModel estimates one operator's latency in microseconds:
//
//	us = FixedUS + PerElemUS * output_elements + PerMACUS * mac_count
//
// mac_count is nonzero only for conv/matmul style operators. Values come
// straight from the chip's per-op timing table in the descriptor.
type TimeModel struct {
	FixedUS   float64 `json:"fixed_us"`
	PerElemUS float64 `json:"per_elem_us"`
	PerMACUS  float64 `json:"per_mac_us,omitempty"`
}

// OpTiming holds the timing models for one operator type on each processor.
type OpTiming struct {
	CPU TimeModel `json:"cpu"`
	NPU TimeModel `json:"npu,omitempty"`
}

// Bandwidth describes the link between CPU and accelerator, in megabytes
// per second (1 MB = 1e6 bytes). Zero means no accelerator is present.
type Bandwidth struct {
	HostToNPU float64 `json:"host_to_npu_mbps"`
	NPUToHost float64 `json:"npu_to_host_mbps"`
}

// NPUCap is the accelerator capability block.
type NPUCap struct {
	Name string `json:"name"`
	// SupportedOps maps operator type to the compute precisions the NPU can
	// execute it at. An operator may run on the NPU only when one of these
	// precisions satisfies its minimum precision requirement.
	SupportedOps map[string][]ir.DType `json:"supported_ops"`
}

// Device is one phone/chip descriptor.
type Device struct {
	Name           string  `json:"name"`
	Vendor         string  `json:"vendor"`
	HasAccelerator bool    `json:"has_accelerator"`
	NPU            *NPUCap `json:"npu,omitempty"`
	// MemoryBytes caps a single accelerator segment's live tensors.
	MemoryBytes int64 `json:"memory_bytes"`
	// HostMemoryBytes caps a single CPU segment's live tensors.
	HostMemoryBytes int64               `json:"host_memory_bytes"`
	TimingUS        map[string]OpTiming `json:"timing_us"`
	Link            Bandwidth           `json:"link"`
}

// Load parses and validates one device descriptor file.
func Load(path string) (*Device, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	d := &Device{}
	if err := json.Unmarshal(data, d); err != nil {
		return nil, fmt.Errorf("parse %s: %w", path, err)
	}
	if err := d.Validate(); err != nil {
		return nil, fmt.Errorf("device %s: %w", filepath.Base(path), err)
	}
	return d, nil
}

// LoadDir loads every *.json descriptor in a directory, sorted by name.
// This is how the web server discovers phones: new files appear with no
// code change or recompilation.
func LoadDir(dir string) ([]*Device, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []*Device
	for _, e := range entries {
		if e.IsDir() || filepath.Ext(e.Name()) != ".json" {
			continue
		}
		d, err := Load(filepath.Join(dir, e.Name()))
		if err != nil {
			return nil, err
		}
		out = append(out, d)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}

// Validate enforces descriptor consistency so a bad file fails loudly at
// load time rather than deep inside compilation.
func (d *Device) Validate() error {
	if d.Name == "" {
		return fmt.Errorf("missing name")
	}
	if d.MemoryBytes <= 0 || d.HostMemoryBytes <= 0 {
		return fmt.Errorf("memory limits must be positive")
	}
	if d.TimingUS == nil || len(d.TimingUS) == 0 {
		return fmt.Errorf("missing timing table")
	}
	for _, op := range ir.SupportedOps {
		t, ok := d.TimingUS[op]
		if !ok {
			return fmt.Errorf("timing table missing cpu entry for op %q", op)
		}
		if t.CPU.FixedUS < 0 || t.CPU.PerElemUS < 0 || t.CPU.PerMACUS < 0 {
			return fmt.Errorf("op %q has negative cpu timing coefficients", op)
		}
	}
	if d.HasAccelerator {
		if d.NPU == nil || len(d.NPU.SupportedOps) == 0 {
			return fmt.Errorf("has_accelerator=true but npu block is empty")
		}
		if d.Link.HostToNPU <= 0 || d.Link.NPUToHost <= 0 {
			return fmt.Errorf("accelerator present but link bandwidth unset")
		}
		for op, dtypes := range d.NPU.SupportedOps {
			if !knownOp(op) {
				return fmt.Errorf("npu lists unknown op %q", op)
			}
			if len(dtypes) == 0 {
				return fmt.Errorf("npu op %q has no precisions", op)
			}
			for _, dt := range dtypes {
				if ir.PrecisionRank(dt) == 0 {
					return fmt.Errorf("npu op %q has unknown dtype %q", op, dt)
				}
			}
			t, ok := d.TimingUS[op]
			if !ok || (t.NPU == TimeModel{}) {
				return fmt.Errorf("npu supports %q but timing table has no npu model", op)
			}
			if t.NPU.FixedUS < 0 || t.NPU.PerElemUS < 0 || t.NPU.PerMACUS < 0 {
				return fmt.Errorf("op %q has negative npu timing coefficients", op)
			}
		}
	} else if d.NPU != nil {
		return fmt.Errorf("npu block set but has_accelerator=false")
	}
	return nil
}

func knownOp(op string) bool {
	for _, s := range ir.SupportedOps {
		if s == op {
			return true
		}
	}
	return false
}

// NPUCapability reports whether the accelerator can run opType while meeting
// minPrecision. When true it also returns the weakest supported precision
// that qualifies, which is what gets deployed (aggressive quantization is
// the realistic phone behavior and minimizes accelerator memory).
func (d *Device) NPUCapability(opType string, minPrecision ir.DType) (ir.DType, bool) {
	if !d.HasAccelerator {
		return "", false
	}
	dtypes, ok := d.NPU.SupportedOps[opType]
	if !ok {
		return "", false
	}
	need := ir.PrecisionRank(minPrecision)
	best := ir.DType("")
	for _, dt := range dtypes {
		if ir.PrecisionRank(dt) >= need {
			if best == "" || ir.PrecisionRank(dt) < ir.PrecisionRank(best) {
				best = dt
			}
		}
	}
	if best == "" {
		return "", false
	}
	return best, true
}

// EstimateUS computes the timing-table estimate for one operator.
func (d *Device) EstimateUS(opType string, proc Processor, outElems, macs int64) float64 {
	t, ok := d.TimingUS[opType]
	if !ok {
		return 0
	}
	m := t.CPU
	if proc == ProcNPU {
		m = t.NPU
	}
	return m.FixedUS + float64(outElems)*m.PerElemUS + float64(macs)*m.PerMACUS
}

// TransferUS converts a byte count over the CPU<->NPU link into microseconds.
func (d *Device) TransferUS(bytes int64, toNPU bool) float64 {
	if bytes <= 0 || !d.HasAccelerator {
		return 0
	}
	mbps := d.Link.HostToNPU
	if !toNPU {
		mbps = d.Link.NPUToHost
	}
	// MB/s with MB = 1e6 bytes: us = bytes / mbps.
	return float64(bytes) / mbps
}

// MemoryLimit returns the per-segment memory budget of a processor domain.
func (d *Device) MemoryLimit(proc Processor) int64 {
	if proc == ProcNPU {
		return d.MemoryBytes
	}
	return d.HostMemoryBytes
}
