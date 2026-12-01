package ir

// Rng is a small deterministic xorshift64* generator. Using our own PRNG
// keeps generated graphs, weights and tolerances bit-identical across Go
// versions and platforms, which the self-test suite relies on.
type Rng struct {
	state uint64
}

func NewRng(seed int64) *Rng {
	s := uint64(seed)
	if s == 0 {
		s = 0x9e3779b97f4a7c15
	}
	return &Rng{state: s}
}

// Uint64 returns the next pseudo-random uint64.
func (r *Rng) Uint64() uint64 {
	// xorshift64*
	x := r.state
	x ^= x >> 12
	x ^= x << 25
	x ^= x >> 27
	r.state = x
	return x * 0x2545F4914F6CDD1D
}

// Intn returns a value in [0, n).
func (r *Rng) Intn(n int) int {
	if n <= 0 {
		panic("Rng.Intn: non-positive bound")
	}
	return int(r.Uint64() % uint64(n))
}

// IntRange returns a value in [lo, hi].
func (r *Rng) IntRange(lo, hi int) int {
	if hi < lo {
		panic("Rng.IntRange: empty range")
	}
	return lo + r.Intn(hi-lo+1)
}

// Float64 returns a value in [0, 1).
func (r *Rng) Float64() float64 {
	return float64(r.Uint64()>>11) / float64(uint64(1)<<53)
}

// FloatRange returns a value in [lo, hi).
func (r *Rng) FloatRange(lo, hi float64) float64 {
	return lo + r.Float64()*(hi-lo)
}

// Bool returns true with probability p.
func (r *Rng) Bool(p float64) bool {
	return r.Float64() < p
}

// Pick returns one element of choices.
func (r *Rng) Pick(choices []string) string {
	return choices[r.Intn(len(choices))]
}
