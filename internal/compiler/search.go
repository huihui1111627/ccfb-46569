package compiler

import (
	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
	"mushroomcc/internal/numeric"
)

// OpMACs returns the multiply-accumulate count for conv/matmul style ops;
// zero for elementwise and shape ops.
func OpMACs(g *ir.Graph, op *ir.Op) int64 {
	t := g.Tensors[op.Outputs[0]]
	outElems := t.NumElements()
	switch op.Type {
	case "matmul":
		// output [m,n], inner dim k
		return outElems * int64(g.Tensors[op.Inputs[1]].Shape[0])
	case "conv2d":
		w := g.Tensors[op.Inputs[1]]
		ic, r, s := w.Shape[1], w.Shape[2], w.Shape[3]
		return outElems * int64(ic*r*s)
	case "depthwise_conv2d":
		w := g.Tensors[op.Inputs[1]]
		r, s := w.Shape[2], w.Shape[3]
		return outElems * int64(r*s)
	default:
		return 0
	}
}

// placementCost evaluates one full placement. It sums per-op timing-table
// estimates plus the cost of moving every tensor that crosses a processor
// boundary. Weights staged onto the NPU for the first time count too, which
// keeps a placement that constantly ping-pongs large constants honest.
func placementCost(g *ir.Graph, d *device.Device, elig map[string]Eligibility,
	place map[string]numeric.Placement) (computeUS, transferUS float64, transferBytes int64) {
	for _, op := range g.Ops {
		t := g.Tensors[op.Outputs[0]]
		pl := place[op.Name]
		computeUS += d.EstimateUS(op.Type, pl.Proc, t.NumElements(), OpMACs(g, op))
	}
	// Transfer for each tensor whose producer and a consumer sit on
	// different processors.
	consumers := g.Consumers()
	for name, t := range g.Tensors {
		producerProc := device.ProcCPU
		if t.Producer != "" {
			producerProc = place[t.Producer].Proc
		}
		need := map[device.Processor]bool{}
		for _, c := range consumers[name] {
			need[place[c].Proc] = true
		}
		if t.IsInput && len(need) > 0 {
			producerProc = device.ProcCPU // inputs originate in host memory
		}
		for proc := range need {
			if proc != producerProc {
				transferBytes += t.NumBytes()
				if proc == device.ProcNPU {
					transferUS += d.TransferUS(t.NumBytes(), true)
				} else {
					transferUS += d.TransferUS(t.NumBytes(), false)
				}
			}
		}
	}
	return computeUS, transferUS, transferBytes
}

// legalPlacements expands the search space: one entry per op, listing the
// processors it is allowed to run on.
func legalPlacements(elig []Eligibility) [][]bool {
	opts := make([][]bool, len(elig))
	for i, e := range elig {
		opts[i] = []bool{false} // CPU is always legal
		if e.NPUOK {
			opts[i] = append(opts[i], true)
		}
	}
	return opts
}

// ExhaustiveSearch enumerates every legal placement (at most 2^len(ops)
// combinations) and returns the one with minimum total estimated time. It
// is used on small graphs to establish the optimum the heuristic is judged
// against.
func ExhaustiveSearch(g *ir.Graph, d *device.Device, elig []Eligibility) SearchResult {
	eligMap := mapElig(elig)
	opts := legalPlacements(elig)
	best := SearchResult{TotalUS: inf}
	var rec func(i int, cur map[string]numeric.Placement)
	rec = func(i int, cur map[string]numeric.Placement) {
		if i == len(elig) {
			score := evaluate(g, d, eligMap, cur)
			if score.TotalUS < best.TotalUS {
				best = score
			}
			return
		}
		for _, onNPU := range opts[i] {
			pl, _ := placementFromEligibility(elig[i], onNPU)
			cur[elig[i].OpName] = pl
			rec(i+1, cur)
		}
	}
	rec(0, map[string]numeric.Placement{})
	return best
}

// ExhaustiveFeasibleSearch enumerates every legal placement but only keeps
// ones whose memory-aware segmentation succeeds within every domain limit.
// The returned optimum is therefore truly deployable on the device — the
// correct yardstick for a memory-constrained heuristic, since an
// unconstrained optimum might not fit in NPU memory and would crash the app.
// The returned SearchResult's cost already reflects any memory-driven
// retargets, so it is directly comparable with Compile's plan.
func ExhaustiveFeasibleSearch(g *ir.Graph, d *device.Device, elig []Eligibility) (SearchResult, []Segment, bool) {
	eligMap := mapElig(elig)
	opts := legalPlacements(elig)
	best := SearchResult{TotalUS: inf}
	var bestSegs []Segment
	found := false
	var rec func(i int, cur map[string]numeric.Placement)
	rec = func(i int, cur map[string]numeric.Placement) {
		if i == len(elig) {
			segs, _, finalPlace, err := BuildSegments(g, d, cur, eligMap)
			if err != nil {
				return // placement cannot be made memory-legal
			}
			score := evaluate(g, d, eligMap, finalPlace)
			if score.TotalUS < best.TotalUS {
				best = score
				bestSegs = segs
				found = true
			}
			return
		}
		for _, onNPU := range opts[i] {
			pl, _ := placementFromEligibility(elig[i], onNPU)
			cur[elig[i].OpName] = pl
			rec(i+1, cur)
		}
	}
	rec(0, map[string]numeric.Placement{})
	return best, bestSegs, found
}

// BeamSearch keeps the best BeamWidth partial placements while scanning ops
// in topological order. Scoring partial solutions with the same transfer
// rule as full ones means locality decisions are made with real boundary
// costs, not just per-op speed.
func BeamSearch(g *ir.Graph, d *device.Device, elig []Eligibility, beamWidth int) SearchResult {
	if beamWidth < 1 {
		beamWidth = 1
	}
	eligMap := mapElig(elig)
	beams := []map[string]numeric.Placement{{}}
	for idx, e := range elig {
		var next []map[string]numeric.Placement
		for _, cur := range beams {
			choices := []bool{false}
			if e.NPUOK {
				choices = []bool{false, true}
			}
			for _, onNPU := range choices {
				pl, _ := placementFromEligibility(e, onNPU)
				clone := make(map[string]numeric.Placement, len(cur)+1)
				for k, v := range cur {
					clone[k] = v
				}
				clone[e.OpName] = pl
				next = append(next, clone)
			}
		}
		// Rank partial placements with the cost over the ops assigned so far.
		// Deduplicate identical placement maps first: many branches converge
		// to the same assignment, and letting them fill the beam starves
		// genuinely different (NPU-heavy vs CPU-heavy) prefixes.
		uniq := make(map[string]scored, len(next))
		for _, pl := range next {
			key := placementSignature(pl, elig[:idx+1])
			s := partialCost(g, d, pl)
			if old, ok := uniq[key]; !ok || s < old.score {
				uniq[key] = scored{pl: pl, score: s}
			}
		}
		ranked := make([]scored, 0, len(uniq))
		for _, v := range uniq {
			ranked = append(ranked, v)
		}
		// Simple insertion-based top-k; candidate counts are small.
		for i := 1; i < len(ranked); i++ {
			for j := i; j > 0 && ranked[j].score < ranked[j-1].score; j-- {
				ranked[j], ranked[j-1] = ranked[j-1], ranked[j]
			}
		}
		ranked = pruneDiverse(ranked, beamWidth, elig[:idx+1])
		beams = beams[:0]
		for _, r := range ranked {
			beams = append(beams, r.pl)
		}
	}
	best := SearchResult{TotalUS: inf}
	for _, pl := range beams {
		if s := evaluate(g, d, eligMap, pl); s.TotalUS < best.TotalUS {
			best = s
		}
	}
	return best
}

const inf = float64(1 << 60)

// scored is a partial placement with its prefix cost.
type scored struct {
	pl    map[string]numeric.Placement
	score float64
}

// SearchResult is one evaluated placement.
type SearchResult struct {
	Placement     map[string]numeric.Placement
	ComputeUS     float64
	TransferUS    float64
	TransferBytes int64
	TotalUS       float64
}

func evaluate(g *ir.Graph, d *device.Device, elig map[string]Eligibility,
	pl map[string]numeric.Placement) SearchResult {
	comp, xfer, bytes := placementCost(g, d, elig, pl)
	return SearchResult{
		Placement:     pl,
		ComputeUS:     comp,
		TransferUS:    xfer,
		TransferBytes: bytes,
		TotalUS:       comp + xfer,
	}
}

// partialCost scores an assignment covering a prefix of the topo order:
// compute for placed ops plus transfer time on edges whose both ends are
// known.
func partialCost(g *ir.Graph, d *device.Device, pl map[string]numeric.Placement) float64 {
	cost := 0.0
	consumers := g.Consumers()
	placed := map[string]bool{}
	for name := range pl {
		placed[name] = true
	}
	for _, op := range g.Ops {
		p, ok := pl[op.Name]
		if !ok {
			continue
		}
		t := g.Tensors[op.Outputs[0]]
		cost += d.EstimateUS(op.Type, p.Proc, t.NumElements(), OpMACs(g, op))
	}
	for name, t := range g.Tensors {
		var producerProc device.Processor
		known := false
		if t.Producer == "" {
			producerProc, known = device.ProcCPU, true
		} else if placed[t.Producer] {
			producerProc, known = pl[t.Producer].Proc, true
		}
		if !known {
			continue
		}
		for _, c := range consumers[name] {
			if !placed[c] {
				continue
			}
			if cp := pl[c].Proc; cp != producerProc {
				toNPU := cp == device.ProcNPU
				cost += d.TransferUS(t.NumBytes(), toNPU)
			}
		}
	}
	return cost
}

func mapElig(elig []Eligibility) map[string]Eligibility {
	m := make(map[string]Eligibility, len(elig))
	for _, e := range elig {
		m[e.OpName] = e
	}
	return m
}

// placementSignature serializes a prefix assignment so duplicate branches
// can be detected: one byte per assigned op, 'N' for NPU and 'C' for CPU.
func placementSignature(pl map[string]numeric.Placement, prefix []Eligibility) string {
	b := make([]byte, len(prefix))
	for i, e := range prefix {
		if pl[e.OpName].Proc == device.ProcNPU {
			b[i] = 'N'
		} else {
			b[i] = 'C'
		}
	}
	return string(b)
}

// pruneDiverse keeps the cheapest beamWidth prefixes but guarantees that the
// best NPU-using and best CPU-only prefix both survive. Without this, an
// all-CPU prefix (zero transfer cost early on) would fill the beam before
// later compute savings of an NPU run could ever materialize.
func pruneDiverse(ranked []scored, beamWidth int, prefix []Eligibility) []scored {
	if len(ranked) <= beamWidth {
		return ranked
	}
	keep := make([]scored, 0, beamWidth)
	var bestNPU, bestCPU *scored
	for i := range ranked {
		last := prefix[len(prefix)-1].OpName
		if ranked[i].pl[last].Proc == device.ProcNPU && bestNPU == nil {
			bestNPU = &ranked[i]
		}
		if bestCPU == nil {
			bestCPU = &ranked[i]
		}
		if bestNPU != nil && bestCPU != nil {
			break
		}
	}
	seen := map[string]bool{}
	add := func(s scored) {
		if len(keep) >= beamWidth {
			return
		}
		key := placementSignature(s.pl, prefix)
		if seen[key] {
			return
		}
		seen[key] = true
		keep = append(keep, s)
	}
	if bestNPU != nil {
		add(*bestNPU)
	}
	if bestCPU != nil {
		add(*bestCPU)
	}
	for _, s := range ranked {
		add(s)
	}
	return keep
}
