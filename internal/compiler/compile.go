package compiler

import (
	"fmt"

	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
	"mushroomcc/internal/numeric"
)

// OpDecision is the per-operator result shown on the web page.
type OpDecision struct {
	Name         string           `json:"name"`
	Type         string           `json:"type"`
	Processor    device.Processor `json:"processor"`
	Precision    ir.DType         `json:"precision"`
	MinPrecision ir.DType         `json:"min_precision"`
	SegmentIndex int              `json:"segment_index"`
	Fallback     bool             `json:"fallback"`
	FallbackNote string           `json:"fallback_note"`
	EstimatedUS  float64          `json:"estimated_us"`
	MeasuredUS   float64          `json:"measured_us"`
}

// Plan is the complete deployment artifact for one graph on one device.
type Plan struct {
	ModelName      string                       `json:"model_name"`
	DeviceName     string                       `json:"device_name"`
	Decisions      []OpDecision                 `json:"decisions"`
	Segments       []Segment                    `json:"segments"`
	Moves          []DataMove                   `json:"moves"`
	TotalMoveBytes int64                        `json:"total_move_bytes"`
	EstimatedUS    float64                      `json:"estimated_us"`
	MeasuredUS     float64                      `json:"measured_us"`
	PeakHostBytes  int64                        `json:"peak_host_bytes"`
	PeakNPUBytes   int64                        `json:"peak_npu_bytes"`
	Placement      map[string]numeric.Placement `json:"placement"`
}

// Options controls the compiler.
type Options struct {
	// BeamWidth bounds the placement heuristic. Exhaustive testing ignores
	// this and enumerates everything.
	BeamWidth int
	// JitterSeed makes simulated timing measurements deterministic.
	JitterSeed int64
}

// DefaultOptions used by the web server and CLI.
func DefaultOptions() Options {
	return Options{BeamWidth: 8, JitterSeed: 424242}
}

// Compile runs the full pipeline: eligibility check, placement search,
// memory-aware segmentation and timing estimation.
func Compile(g *ir.Graph, d *device.Device, opts Options) (*Plan, error) {
	if err := g.Validate(); err != nil {
		return nil, fmt.Errorf("invalid graph: %w", err)
	}
	if opts.BeamWidth <= 0 {
		opts = DefaultOptions()
	}
	elig, err := CheckEligibility(g, d)
	if err != nil {
		return nil, err
	}
	eligMap := mapElig(elig)

	// Placement and segmentation are solved together by iteration: the beam
	// search minimizes estimated compute+transfer time, but its answer may
	// violate a domain's memory limit; the segmenter then retargets the
	// offending op. Feeding that constraint back into a fresh search lets
	// the beam pick the best placement *among the memory-legal ones* instead
	// of accepting a locally patched, possibly far-from-optimal plan.
	var (
		plan *Plan
	)
	locked := map[string]device.Processor{}
	for iter := 0; iter <= len(g.Ops); iter++ {
		var search SearchResult
		if d.HasAccelerator {
			search = beamWithLocks(g, d, elig, opts.BeamWidth, locked)
		} else {
			pl := map[string]numeric.Placement{}
			for _, e := range elig {
				pl[e.OpName] = numeric.Placement{Proc: device.ProcCPU, Precision: ir.Float32}
			}
			search = evaluate(g, d, eligMap, pl)
		}
		segments, moves, finalPlace, err := BuildSegments(g, d, search.Placement, eligMap)
		if err != nil {
			return nil, fmt.Errorf("compilation for %s on %s failed: %w", g.Name, d.Name, err)
		}
		newLocks := 0
		for name, pl := range finalPlace {
			if want, ok := locked[name]; !ok {
				locked[name] = pl.Proc
				newLocks++
			} else if want != pl.Proc {
				// A previously locked op moved again: update the lock.
				locked[name] = pl.Proc
				newLocks++
			}
		}
		plan = buildPlan(g, d, finalPlace, segments, moves, eligMap, opts)
		if newLocks == 0 {
			break
		}
	}
	return plan, nil
}

// beamWithLocks runs the beam search while forcing named ops onto a fixed
// processor (the memory-aware segmenter's retarget decisions).
func beamWithLocks(g *ir.Graph, d *device.Device, elig []Eligibility,
	beamWidth int, locked map[string]device.Processor) SearchResult {
	if len(locked) == 0 {
		return BeamSearch(g, d, elig, beamWidth)
	}
	patched := make([]Eligibility, len(elig))
	copy(patched, elig)
	for i, e := range patched {
		proc, ok := locked[e.OpName]
		if !ok {
			continue
		}
		if proc == device.ProcCPU {
			patched[i].NPUOK = false
			patched[i].NPUPrec = ""
			patched[i].Reasons = append(e.Reasons, "pinned to CPU by memory-aware segmentation")
		} else {
			patched[i].NPUOK = true
		}
	}
	return BeamSearch(g, d, patched, beamWidth)
}

// buildPlan assembles the final Plan object from a validated placement.
func buildPlan(g *ir.Graph, d *device.Device, finalPlace map[string]numeric.Placement,
	segments []Segment, moves []DataMove, eligMap map[string]Eligibility, opts Options) *Plan {
	comp, xfer, moveBytes := placementCost(g, d, eligMap, finalPlace)

	plan := &Plan{
		ModelName:      g.Name,
		DeviceName:     d.Name,
		Segments:       segments,
		Moves:          moves,
		TotalMoveBytes: moveBytes,
		EstimatedUS:    comp + xfer,
		Placement:      finalPlace,
	}
	for _, s := range segments {
		if s.Processor == device.ProcNPU {
			if s.PeakBytes > plan.PeakNPUBytes {
				plan.PeakNPUBytes = s.PeakBytes
			}
		} else {
			if s.PeakBytes > plan.PeakHostBytes {
				plan.PeakHostBytes = s.PeakBytes
			}
		}
	}

	segOf := map[string]int{}
	for _, s := range segments {
		for _, n := range s.Ops {
			segOf[n] = s.Index
		}
	}
	rng := ir.NewRng(opts.JitterSeed ^ g.Seed)
	for _, op := range g.Ops {
		pl := finalPlace[op.Name]
		e := eligMap[op.Name]
		est := d.EstimateUS(op.Type, pl.Proc,
			g.Tensors[op.Outputs[0]].NumElements(), OpMACs(g, op))
		dec := OpDecision{
			Name:         op.Name,
			Type:         op.Type,
			Processor:    pl.Proc,
			Precision:    pl.Precision,
			MinPrecision: op.MinPrecision,
			SegmentIndex: segOf[op.Name],
			EstimatedUS:  est,
			MeasuredUS:   measureUS(est, rng),
		}
		if pl.Proc == device.ProcCPU && e.NPUOK {
			dec.Fallback = true
			dec.FallbackNote = "kept on CPU by placement search (boundary/memory tradeoff)"
		} else if pl.Proc == device.ProcCPU && !e.NPUOK {
			dec.Fallback = true
			dec.FallbackNote = joinReasons(e.Reasons)
		}
		plan.Decisions = append(plan.Decisions, dec)
		plan.MeasuredUS += dec.MeasuredUS
	}
	linkRng := ir.NewRng(opts.JitterSeed ^ g.Seed ^ 0x5151)
	plan.MeasuredUS += measureUS(xfer, linkRng)
	return plan
}

// measureUS simulates a hardware timing counter: the "true" timing table
// value plus bounded, deterministic per-op perturbation (simulation
// jitter), never more than +/-5%. Real on-device benchmarks deviate from
// analytical estimates for exactly these reasons (cache state, scheduling).
func measureUS(estimate float64, rng *ir.Rng) float64 {
	jitter := 1 + (rng.Float64()*2-1)*0.05
	return estimate * jitter
}
