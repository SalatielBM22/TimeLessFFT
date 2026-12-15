// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

//! Total (never-panicking) buffer partitioning for hot kernels (#63).
//!
//! Plan construction guarantees every kernel buffer length, so these return `None` only on a
//! violated plan invariant; kernels then return early instead of keeping a panic landing pad
//! (and its live index/length registers) on a stage or block loop. Element-level accesses stay
//! exact-length chunks, so no per-element check remains either.

/// `s[from..]`, or empty if `from > s.len()`.
#[inline(always)]
pub(crate) fn tail<T>(s: &[T], from: usize) -> &[T] {
    s.get(from..).unwrap_or_default()
}

/// `s[start..start + len]`, or empty if out of range.
#[inline(always)]
pub(crate) fn seg<T>(s: &[T], start: usize, len: usize) -> &[T] {
    start
        .checked_add(len)
        .and_then(|end| s.get(start..end))
        .unwrap_or_default()
}

/// Mutable [`seg`].
#[inline(always)]
pub(crate) fn seg_mut<T>(s: &mut [T], start: usize, len: usize) -> &mut [T] {
    start
        .checked_add(len)
        .and_then(|end| s.get_mut(start..end))
        .unwrap_or_default()
}

/// `K` consecutive `len`-long parts of `s` (`s[k * len..(k + 1) * len]`).
#[inline(always)]
pub(crate) fn parts<const K: usize, T>(s: &[T], len: usize) -> Option<[&[T]; K]> {
    strided_parts(s, len, len)
}

/// `K` `len`-long parts of `s` starting `stride` apart (`s[k * stride..k * stride + len]`).
#[inline(always)]
pub(crate) fn strided_parts<const K: usize, T>(
    s: &[T],
    stride: usize,
    len: usize,
) -> Option<[&[T]; K]> {
    let mut out: [&[T]; K] = [&[]; K];
    let mut rest = s;
    for (k, slot) in out.iter_mut().enumerate() {
        *slot = rest.get(..len)?;
        if k + 1 < K {
            rest = rest.get(stride..)?;
        }
    }
    Some(out)
}

/// Mutable [`parts`].
#[inline(always)]
pub(crate) fn parts_mut<const K: usize, T>(s: &mut [T], len: usize) -> Option<[&mut [T]; K]> {
    strided_parts_mut(s, len, len)
}

/// Mutable [`strided_parts`] (`len <= stride`, so the parts are disjoint).
#[inline(always)]
pub(crate) fn strided_parts_mut<const K: usize, T>(
    s: &mut [T],
    stride: usize,
    len: usize,
) -> Option<[&mut [T]; K]> {
    if len > stride {
        return None;
    }
    let mut out: [&mut [T]; K] = core::array::from_fn(|_| Default::default());
    let mut rest = s;
    for (k, slot) in out.iter_mut().enumerate() {
        let cur = core::mem::take(&mut rest);
        let (head, tail) = if k + 1 < K {
            cur.split_at_mut_checked(stride)?
        } else {
            (cur, Default::default())
        };
        *slot = head.get_mut(..len)?;
        rest = tail;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_are_exact_and_total() {
        let v: [u32; 10] = core::array::from_fn(|i| i as u32);
        let [a, b, c] = parts::<3, _>(&v, 3).unwrap();
        assert_eq!((a, b, c), (&v[0..3], &v[3..6], &v[6..9]));
        assert!(parts::<4, _>(&v, 3).is_none());
        let [x, y] = strided_parts::<2, _>(&v, 6, 4).unwrap();
        assert_eq!((x, y), (&v[0..4], &v[6..10]));
        assert!(strided_parts::<2, _>(&v, 7, 4).is_none());

        let mut m = v;
        let [p, q] = strided_parts_mut::<2, _>(&mut m, 5, 5).unwrap();
        p[0] = 100;
        q[4] = 200;
        assert_eq!((m[0], m[9]), (100, 200));
        assert!(strided_parts_mut::<2, _>(&mut m, 4, 5).is_none(), "overlap");
        assert!(parts_mut::<3, _>(&mut m, 4).is_none());
    }
}
