// Package numeric simulates operator computation at the precisions found on
// phone chips. All kernels use float64 internally for deterministic
// arithmetic; precision loss is injected explicitly:
//
//   - fp32: cast to IEEE-754 binary32 and back,
//   - fp16: cast to IEEE-754 binary16 (round to nearest even) and back,
//   - int8: symmetric per-tensor quantization onto 255 levels and back.
//
// The same kernels back both the fp32 reference implementation (which never
// injects precision loss) and the simulated on-device executor (which does,
// according to the compiler's placement decisions).
package numeric

import (
	"math"

	"mushroomcc/internal/ir"
)

// Value is a tensor's data plus the logical dtype it is stored at. Values
// always travel as float64 slices; DType only records where quantization
// noise was applied, mirroring how a real toolchain models a quantized
// pipeline numerically.
type Value struct {
	DType ir.DType
	Shape []int
	Data  []float64
}

// F32 rounds one number to binary32.
func F32(x float64) float64 {
	return float64(float32(x))
}

// F16 rounds one number to IEEE-754 binary16 round-to-nearest-even.
func F16(x float64) float64 {
	u := math.Float32bits(float32(x))
	sign := u & 0x80000000
	exp := int((u>>23)&0xff) - 127 + 15
	mant := u & 0x007fffff

	if exp >= 0x1f { // inf or nan, or overflow -> inf
		h := uint16(sign>>16) | 0x7c00
		return float64(math.Float32frombits(halfToFloatBits(h)))
	}
	var out uint16
	switch {
	case exp <= 0:
		if exp < -10 {
			out = uint16(sign >> 16) // underflow to +/- zero
			break
		}
		// subnormal half: shift the implicit 1 into the mantissa
		m := mant | 0x00800000
		shift := uint(14 - exp)
		half := uint32(1) << (shift - 1)
		rounded := (m + half) >> shift
		out = uint16(sign>>16) | uint16(rounded)
	case exp >= 31:
		out = uint16(sign>>16) | 0x7c00
	default:
		// normal: keep top 10 mantissa bits with round-to-nearest-even
		half := uint32(1) << 12
		rounded := mant + half
		newMant := rounded >> 13
		newExp := exp
		if rounded&0x00800000 != 0 {
			// mantissa overflowed into exponent
			newMant = 0
			newExp++
			if newExp >= 31 {
				out = uint16(sign>>16) | 0x7c00
				break
			}
		}
		out = uint16(sign>>16) | uint16(newExp<<10) | uint16(newMant)
	}
	return float64(math.Float32frombits(halfToFloatBits(out)))
}

func halfToFloatBits(h uint16) uint32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h&0x7c00) >> 10
	mant := uint32(h & 0x03ff)
	switch exp {
	case 0:
		if mant == 0 {
			return sign
		}
		// subnormal -> normalize
		for mant&0x0400 == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= ^uint32(0x0400)
		return sign | ((exp + (127 - 15)) << 23) | (mant << 13)
	case 31:
		return sign | 0x7f800000 | (mant << 13)
	default:
		return sign | ((exp + (127 - 15)) << 23) | (mant << 13)
	}
}

// QuantizeInt8 applies symmetric per-tensor int8 quantization and
// dequantization, which injects the rounding error of an 8-bit pipeline.
func QuantizeInt8(x []float64) []float64 {
	maxAbs := 0.0
	for _, v := range x {
		if a := math.Abs(v); a > maxAbs {
			maxAbs = a
		}
	}
	out := make([]float64, len(x))
	if maxAbs == 0 {
		return out
	}
	scale := maxAbs / 127.0
	for i, v := range x {
		q := math.Round(v / scale)
		if q > 127 {
			q = 127
		} else if q < -127 {
			q = -127
		}
		out[i] = q * scale
	}
	return out
}

// Cast applies the storage-cast associated with a dtype. fp32 values are
// rounded to binary32 so the reference also reflects real single precision.
func Cast(x float64, dt ir.DType) float64 {
	switch dt {
	case ir.Float16:
		return F16(x)
	case ir.Int8:
		// int8 noise is applied per tensor in QuantizeInt8, not per scalar.
		return x
	default:
		return F32(x)
	}
}

// castTensor rounds every element of a freshly computed tensor to its
// storage precision.
func castTensor(v *Value) *Value {
	out := &Value{DType: v.DType, Data: make([]float64, len(v.Data))}
	switch v.DType {
	case ir.Int8:
		out.Data = QuantizeInt8(v.Data)
	case ir.Float16:
		for i, x := range v.Data {
			out.Data[i] = F16(x)
		}
	default:
		for i, x := range v.Data {
			out.Data[i] = F32(x)
		}
	}
	return out
}
