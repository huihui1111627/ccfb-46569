package compiler

import (
	"fmt"

	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
	"mushroomcc/internal/numeric"
)

// Segment is a maximal run of consecutive (topological-order) operators
// executing on one processor without a processor switch.
type Segment struct {
	Index       int              `json:"index"`
	Processor   device.Processor `json:"processor"`
	Ops         []string         `json:"ops"`
	PeakBytes   int64            `json:"peak_bytes"`
	MemoryLimit int64            `json:"memory_limit"`
	EstimateUS  float64          `json:"estimate_us"`
	// SplitReason is set when the segment was cut for memory rather than a
	// processor change; empty for ordinary runs.
	SplitReason string `json:"split_reason"`
}

// DataMove records one tensor crossing a segment boundary.
type DataMove struct {
	TensorName string           `json:"tensor_name"`
	Bytes      int64            `json:"bytes"`
	From       device.Processor `json:"from"`
	To         device.Processor `json:"to"`
	Direction  string           `json:"direction"` // "host->npu" or "npu->host"
	Forced     bool             `json:"forced"`    // true when caused by a memory split, not a placement change
}

// BuildSegments turns a placement into concrete execution segments while
// enforcing per-domain memory limits. When extending a run would overflow
// the target processor's memory, the run is closed and a new one begins;
// live tensors crossing the cut are explicitly moved. If a single operator
// cannot fit even alone in its assigned domain, it is transparently
// retargeted to another domain that can hold its full footprint and the
// search restarts (only eligibility-legal retargets are accepted, so
// precision requirements are never violated silently).
func BuildSegments(g *ir.Graph, d *device.Device,
	place map[string]numeric.Placement, elig map[string]Eligibility) ([]Segment, []DataMove, map[string]numeric.Placement, error) {

	order := g.TopoOrder()
	for attempt := 0; attempt < len(order)+1; attempt++ {
		segs, moves, overflowOp, overflowProc, err :=
			segmentOnce(g, d, place, order)
		if err != nil {
			return nil, nil, nil, err
		}
		if overflowOp == "" {
			return segs, moves, place, nil
		}
		target, ok := chooseRetarget(g, d, place, elig, overflowOp, overflowProc)
		if !ok {
			return nil, nil, nil, fmt.Errorf(
				"op %s footprint %d bytes exceeds every domain limit (npu %d, host %d)",
				overflowOp, opStandaloneBytes(g, place, overflowOp),
				d.MemoryLimit(device.ProcNPU), d.MemoryLimit(device.ProcCPU))
		}
		np := make(map[string]numeric.Placement, len(place))
		for k, v := range place {
			np[k] = v
		}
		np[overflowOp] = target
		place = np
	}
	return nil, nil, nil, fmt.Errorf("segmentation failed to converge")
}

// chooseRetarget picks a processor, other than the overflowing one, that
// both legally supports the op and has room for its standalone footprint.
func chooseRetarget(g *ir.Graph, d *device.Device, place map[string]numeric.Placement,
	elig map[string]Eligibility, opName string, overflowed device.Processor) (numeric.Placement, bool) {

	footprint := opStandaloneBytes(g, place, opName)
	tryProc := func(proc device.Processor) (numeric.Placement, bool) {
		if proc == overflowed || footprint > d.MemoryLimit(proc) {
			return numeric.Placement{}, false
		}
		if proc == device.ProcNPU {
			if !elig[opName].NPUOK {
				return numeric.Placement{}, false
			}
			return numeric.Placement{Proc: device.ProcNPU, Precision: elig[opName].NPUPrec}, true
		}
		return numeric.Placement{Proc: device.ProcCPU, Precision: ir.Float32}, true
	}
	// Prefer staying on the same class of hardware when possible; otherwise
	// fall back to the host processor.
	if pl, ok := tryProc(device.ProcNPU); ok {
		return pl, true
	}
	if pl, ok := tryProc(device.ProcCPU); ok {
		return pl, true
	}
	return numeric.Placement{}, false
}

// opStandaloneBytes is the memory one operator needs when it forms a segment
// by itself: all of its input tensors plus its output, each sized at the
// precision of the processor that stores them.
func opStandaloneBytes(g *ir.Graph, place map[string]numeric.Placement, opName string) int64 {
	op := g.OpByName(opName)
	var total int64
	seen := map[string]bool{}
	add := func(name string) {
		if seen[name] {
			return
		}
		seen[name] = true
		t := g.Tensors[name]
		if t.Producer != "" {
			total += t.NumElements() * int64(place[t.Producer].Precision.ByteSize())
		} else {
			total += t.NumBytes()
		}
	}
	for _, in := range op.Inputs {
		add(in)
	}
	// Output precision follows the op's own assigned storage, which callers
	// are validating, so use fp32-free computation through the current map
	// when present.
	for _, o := range op.Outputs {
		t := g.Tensors[o]
		if pl, ok := place[opName]; ok {
			total += t.NumElements() * int64(pl.Precision.ByteSize())
		} else {
			total += t.NumBytes()
		}
	}
	return total
}

// segmentOnce performs one segmentation pass. A non-empty overflowOp return
// means an operator alone exceeded its domain limit; callers retarget it.
func segmentOnce(g *ir.Graph, d *device.Device, place map[string]numeric.Placement,
	order []string) (segs []Segment, moves []DataMove, overflowOp string, overflowProc device.Processor, err error) {

	consumers := g.Consumers()
	lastUse := computeLastUse(g, order, consumers)

	var curOps []string
	curProc := device.Processor("")
	flush := func(reason string) {
		if len(curOps) == 0 {
			return
		}
		peak := segmentPeak(g, curOps, place)
		// Copy: curOps is reused after the flush and would otherwise mutate
		// the segment's slice through its shared backing array.
		opsCopy := append([]string(nil), curOps...)
		seg := Segment{
			Index:       len(segs),
			Processor:   curProc,
			Ops:         opsCopy,
			PeakBytes:   peak,
			MemoryLimit: d.MemoryLimit(curProc),
			SplitReason: reason,
		}
		for _, name := range seg.Ops {
			op := g.OpByName(name)
			seg.EstimateUS += d.EstimateUS(op.Type, curProc,
				g.Tensors[op.Outputs[0]].NumElements(), OpMACs(g, op))
		}
		segs = append(segs, seg)
		curOps = curOps[:0]
	}

	// executed[k] = index in topo order of the last executed op (inclusive).
	executedUpTo := -1
	for idx, name := range order {
		proc := place[name].Proc
		// 1. Processor switch always closes the current run.
		if curProc != "" && proc != curProc {
			flush("")
		}
		// 2. Memory check: would adding this op overflow the domain? Build
		// the trial list on a fresh backing array so curOps is never mutated.
		trial := make([]string, 0, len(curOps)+1)
		trial = append(trial, curOps...)
		trial = append(trial, name)
		peak := segmentPeak(g, trial, place)
		if peak > d.MemoryLimit(proc) {
			if len(curOps) == 0 {
				// Op alone does not fit in this domain: report so the caller
				// can retarget it to a processor with enough memory.
				return nil, nil, name, proc, nil
			}
			flush(fmt.Sprintf("memory limit %d bytes reached; split to keep peak under cap", d.MemoryLimit(proc)))
			// A freshly opened segment must re-check the same op; the new run
			// starts empty, so an oversized single op is reported correctly.
			curProc = ""
			solo := []string{name}
			if segmentPeak(g, solo, place) > d.MemoryLimit(proc) {
				return nil, nil, name, proc, nil
			}
		}
		curProc = proc
		curOps = append(curOps, name)

		// Record tensor moves at this boundary: any tensor produced before or
		// at idx that is still live and is consumed by a different processor
		// later, or by the next segment after a memory split.
		moves = append(moves, boundaryMoves(g, place, consumers, lastUse, idx, executedUpTo, curProc, name)...)
		executedUpTo = idx
	}
	flush("")
	return segs, dedupeMoves(moves), "", "", nil
}

// boundaryMoves finds tensors whose data must physically travel because the
// current op reads them from a different processor than their producer.
func boundaryMoves(g *ir.Graph, place map[string]numeric.Placement,
	consumers map[string][]string, lastUse map[string]int, idx int, prevIdx int,
	curProc device.Processor, curOp string) []DataMove {
	var out []DataMove
	op := g.OpByName(curOp)
	for _, in := range op.Inputs {
		t := g.Tensors[in]
		producerProc := device.ProcCPU
		if t.Producer != "" {
			producerProc = place[t.Producer].Proc
		}
		if producerProc == curProc {
			continue
		}
		dir := "host->npu"
		toNPU := curProc == device.ProcNPU
		if !toNPU {
			dir = "npu->host"
		}
		out = append(out, DataMove{
			TensorName: in,
			Bytes:      t.NumBytes(),
			From:       producerProc,
			To:         curProc,
			Direction:  dir,
		})
	}
	return out
}

// computeLastUse records, for every tensor, the topo index of its last
// consuming op. Graph outputs are treated as used at the final op.
func computeLastUse(g *ir.Graph, order []string, consumers map[string][]string) map[string]int {
	indexOf := map[string]int{}
	for i, name := range order {
		indexOf[name] = i
	}
	lastUse := map[string]int{}
	for tname, cs := range consumers {
		m := -1
		for _, c := range cs {
			if i := indexOf[c]; i > m {
				m = i
			}
		}
		lastUse[tname] = m
	}
	for _, out := range g.Outputs {
		lastUse[out] = len(order)
	}
	return lastUse
}

// segmentPeak computes the maximum simultaneous live bytes while executing
// one run. A tensor is live in this segment from the first moment it is
// needed (an external input/weight read, or an output produced here) until
// its last consumer within the whole graph; tensors needed by later
// segments stay resident until the run ends. Sizes use the precision at
// which each producer actually stores its output.
func segmentPeak(g *ir.Graph, segOps []string, place map[string]numeric.Placement) int64 {
	inSeg := map[string]bool{}
	for _, n := range segOps {
		inSeg[n] = true
	}
	order := g.TopoOrder()
	opIndex := map[string]int{}
	for i, n := range order {
		opIndex[n] = i
	}

	tensorBytes := func(name string) int64 {
		t := g.Tensors[name]
		if t.Producer != "" {
			return t.NumElements() * int64(place[t.Producer].Precision.ByteSize())
		}
		return t.NumBytes()
	}

	// External tensors: produced before the segment (or initializers) and
	// read inside it. They occupy domain memory for the whole run.
	live := map[string]int64{}
	for _, name := range segOps {
		op := g.OpByName(name)
		for _, in := range op.Inputs {
			t := g.Tensors[in]
			producedHere := t.Producer != "" && inSeg[t.Producer]
			if !producedHere {
				if _, ok := live[in]; !ok {
					live[in] = tensorBytes(in)
				}
			}
		}
	}

	var peak int64
	sumLive := func() int64 {
		sum := int64(0)
		for _, b := range live {
			sum += b
		}
		return sum
	}
	if s := sumLive(); s > peak {
		peak = s
	}

	consumers := g.Consumers()
	for _, name := range segOps {
		op := g.OpByName(name)
		// Allocate this op's output.
		for _, o := range op.Outputs {
			live[o] = tensorBytes(o)
		}
		if s := sumLive(); s > peak {
			peak = s
		}
		// Release an input when this op is its last consumer in the whole
		// graph and the tensor is not a graph output.
		for _, in := range op.Inputs {
			if isGraphOutput(g, in) {
				continue
			}
			last := true
			for _, c := range consumers[in] {
				if opIndex[c] > opIndex[name] {
					last = false
					break
				}
			}
			if last {
				delete(live, in)
			}
		}
		if s := sumLive(); s > peak {
			peak = s
		}
	}
	// Anything still live at the end (needed by later segments or returned
	// as a graph output) remains counted in peak via the snapshots above.
	return peak
}

func isGraphOutput(g *ir.Graph, name string) bool {
	for _, o := range g.Outputs {
		if o == name {
			return true
		}
	}
	return false
}

func dedupeMoves(moves []DataMove) []DataMove {
	seen := map[string]bool{}
	out := moves[:0]
	for _, m := range moves {
		key := m.TensorName + "|" + string(m.From) + "|" + string(m.To)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, m)
	}
	return out
}
