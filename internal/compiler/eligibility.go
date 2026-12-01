// Package compiler turns an operator graph plus a device descriptor into an
// executable deployment plan: which operator runs on which processor at
// which precision, how the graph is segmented, what crosses the
// CPU<->accelerator link, and the estimated time and memory cost.
package compiler

import (
	"fmt"

	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
	"mushroomcc/internal/numeric"
)

// Eligibility explains for every op where it may run and why.
type Eligibility struct {
	OpName  string   `json:"op_name"`
	OpType  string   `json:"op_type"`
	NPUOK   bool     `json:"npu_ok"`
	NPUPrec ir.DType `json:"npu_prec"`
	CPUOK   bool     `json:"cpu_ok"`
	Reasons []string `json:"reasons"`
}

// CheckEligibility walks the graph once and resolves every op against the
// target chip's capability table. The CPU is the universal fallback; an op
// only goes to the accelerator when op type, dtype support AND precision
// requirement are all satisfied.
func CheckEligibility(g *ir.Graph, d *device.Device) ([]Eligibility, error) {
	out := make([]Eligibility, 0, len(g.Ops))
	for _, op := range g.Ops {
		e := Eligibility{OpName: op.Name, OpType: op.Type, CPUOK: true}
		if !d.HasAccelerator {
			e.Reasons = append(e.Reasons, "device has no neural accelerator")
			out = append(out, e)
			continue
		}
		dtypes, supported := d.NPU.SupportedOps[op.Type]
		if !supported {
			e.Reasons = append(e.Reasons, fmt.Sprintf("accelerator does not implement %s", op.Type))
			out = append(out, e)
			continue
		}
		prec, ok := d.NPUCapability(op.Type, op.MinPrecision)
		if !ok {
			e.Reasons = append(e.Reasons, fmt.Sprintf(
				"accelerator supports %s only at %v but op requires %s",
				op.Type, dtypes, op.MinPrecision))
			out = append(out, e)
			continue
		}
		e.NPUOK = true
		e.NPUPrec = prec
		out = append(out, e)
	}
	return out, nil
}

// placementFromEligibility resolves one op to a concrete placement.
func placementFromEligibility(e Eligibility, onNPU bool) (numeric.Placement, string) {
	if onNPU && e.NPUOK {
		return numeric.Placement{Proc: device.ProcNPU, Precision: e.NPUPrec}, ""
	}
	reason := ""
	if onNPU {
		reason = joinReasons(e.Reasons)
	}
	// CPU always computes at the graph's logical precision fp32.
	return numeric.Placement{Proc: device.ProcCPU, Precision: ir.Float32}, reason
}

func joinReasons(rs []string) string {
	s := ""
	for i, r := range rs {
		if i > 0 {
			s += "; "
		}
		s += r
	}
	return s
}
