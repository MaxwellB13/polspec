//! A keyed pseudo-random permutation of `[0, domain)`.
//!
//! A unique column's value at row `r` is `decode(permutation.apply(r))`:
//! distinct rows get distinct indices, so distinct values, and a row's value
//! depends on nothing but the row and the seed. So a column is unique over the
//! whole frame however it is batched, any window of rows is the whole
//! column's slice, chunks fill in parallel, and nothing is held but the output
//! -- no set of values already drawn, and no memory in proportion to anything.
//!
//! The permutation is a Feistel network over the fewest bits that hold the
//! domain, split into a high half of `ceil(bits / 2)` bits and a low half of
//! `floor(bits / 2)`. A Feistel network is a bijection on `[0, 2^bits)`
//! whatever its round function -- an unbalanced one too, as long as each
//! round's output is masked to the half it is mixed into -- and walking the
//! cycle -- applying it again to an index that lands past `domain` -- stays
//! inside the cycle the start is on, so the first index back in range is a
//! bijection on `[0, domain)` too. `2^bits < 2 * domain`, so the walk takes
//! fewer than two steps on average.

use rayon::prelude::*;

/// Rounds of the network: the four that make a Feistel network a
/// pseudo-random permutation in theory (Luby-Rackoff), with a round
/// function -- the splitmix64 finaliser -- that reaches every output bit
/// from every input bit. 1.x took eight.
const ROUNDS: usize = 4;

/// The indices `apply_run` takes through the network together.
const RUN: usize = 256;

pub struct Permutation {
    domain: u128,
    /// Width of the low half; the high half is `bits - low`, one more when
    /// `bits` is odd.
    low: u32,
    high: u32,
    keys: [u64; ROUNDS],
}

impl Permutation {
    /// A permutation of `[0, domain)`, keyed by `seed`. `domain` must be
    /// positive.
    pub fn new(domain: u128, seed: u64) -> Self {
        assert!(domain > 0, "a permutation needs a non-empty domain");
        let bits = (128 - (domain - 1).leading_zeros()).max(2);
        let low = bits / 2;
        let mut state = seed;
        let keys = std::array::from_fn(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            mix(state)
        });
        Permutation {
            domain,
            low,
            high: bits - low,
            keys,
        }
    }

    /// Where `index` goes. `index` must be below the domain.
    #[inline]
    pub fn apply(&self, index: u128) -> u128 {
        debug_assert!(
            index < self.domain,
            "{index} is outside [0, {})",
            self.domain
        );
        if self.high <= 32 {
            return self.apply_narrow(index as u64) as u128;
        }
        self.apply_wide(index)
    }

    /// `apply` for a domain of at most 2^64, whose halves are at most 32
    /// bits: the same network in 64-bit arithmetic, so the same outputs at
    /// a fraction of the cost. `last` rather than the domain, which 2^64
    /// itself would overflow.
    #[inline]
    fn apply_narrow(&self, index: u64) -> u64 {
        let last = (self.domain - 1) as u64;
        let mut x = index;
        loop {
            x = self.network_narrow(x);
            if x <= last {
                return x;
            }
        }
    }

    /// `apply` of `first`, `first + 1`, ... into each slot of `out` in turn:
    /// the same outputs, computed a block at a time. Every index takes one
    /// pass of the network with no branch between them, so the rows overlap
    /// in the processor; the few that landed past the domain walk again
    /// together. `first + out.len()` must not pass the domain.
    pub fn apply_run(&self, first: u128, out: &mut [u128]) {
        if self.high > 32 {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = self.apply_wide(first + i as u128);
            }
            return;
        }
        let last = (self.domain - 1) as u64;
        let mut xs = [0u64; RUN];
        let mut strays = [0u16; RUN];
        for (b, block) in out.chunks_mut(RUN).enumerate() {
            let base = first as u64 + (b * RUN) as u64;
            let xs = &mut xs[..block.len()];
            for (i, x) in xs.iter_mut().enumerate() {
                *x = self.network_narrow(base + i as u64);
            }
            let mut k = 0;
            for (i, x) in xs.iter().enumerate() {
                strays[k] = i as u16;
                k += usize::from(*x > last);
            }
            while k > 0 {
                for &i in &strays[..k] {
                    xs[i as usize] = self.network_narrow(xs[i as usize]);
                }
                let mut kept = 0;
                for j in 0..k {
                    let i = strays[j];
                    strays[kept] = i;
                    kept += usize::from(xs[i as usize] > last);
                }
                k = kept;
            }
            for (slot, x) in block.iter_mut().zip(xs.iter()) {
                *slot = *x as u128;
            }
        }
    }

    /// One pass of the network in 64-bit arithmetic, for `apply_narrow` and
    /// `apply_run`.
    #[inline(always)]
    fn network_narrow(&self, x: u64) -> u64 {
        let low = self.low;
        let (low_mask, high_mask) = (mask64(low), mask64(self.high));
        // Rounds in pairs: the first mixes the low half into the high one,
        // the second the high into the low, so after each pair the halves
        // are back where they started.
        let mut left = x >> low;
        let mut right = x & low_mask;
        for [first, second] in self.keys.as_chunks::<2>().0 {
            left ^= mix(right ^ first) & high_mask;
            right ^= mix(left ^ second) & low_mask;
        }
        (left << low) | right
    }

    #[inline]
    fn apply_wide(&self, index: u128) -> u128 {
        let mut x = index;
        loop {
            x = self.network(x);
            if x < self.domain {
                return x;
            }
        }
    }

    #[inline]
    fn network(&self, x: u128) -> u128 {
        let (low_mask, high_mask) = (mask128(self.low), mask128(self.high));
        let mut left = x >> self.low;
        let mut right = x & low_mask;
        for [first, second] in self.keys.as_chunks::<2>().0 {
            // A half is at most 64 bits, so it fits the round function whole.
            left ^= mix(right as u64 ^ first) as u128 & high_mask;
            right ^= mix(left as u64 ^ second) as u128 & low_mask;
        }
        (left << self.low) | right
    }
}

#[inline]
fn mask64(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

#[inline]
fn mask128(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// Positions `start..start + n` of the permutation of `[0, domain)` that
/// `seed` keys: the indices a window of rows takes, so any window is the
/// whole range's slice. Refuses a window that runs past the domain -- there
/// are not that many distinct indices -- naming both.
pub fn window(domain: u64, seed: u64, start: u64, n: u64) -> Result<Vec<u64>, String> {
    let end = start
        .checked_add(n)
        .filter(|end| *end <= domain)
        .ok_or_else(|| {
            format!(
                "rows {start}..{} need {} distinct indices, but the domain holds {domain}",
                start.saturating_add(n),
                start.saturating_add(n)
            )
        })?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let permutation = Permutation::new(domain as u128, seed);
    let mut out = vec![0u64; (end - start) as usize];
    out.par_chunks_mut(PAR_MIN)
        .enumerate()
        .for_each(|(task, out)| {
            let mut at = start as u128 + (task * PAR_MIN) as u128;
            // Small, as it is on the stack: a waiting task runs others above it.
            let mut indices = [0u128; RUN];
            for run in out.chunks_mut(RUN) {
                let indices = &mut indices[..run.len()];
                permutation.apply_run(at, indices);
                at += run.len() as u128;
                for (slot, &index) in run.iter_mut().zip(indices.iter()) {
                    *slot = index as u64;
                }
            }
        });
    Ok(out)
}

/// The permutation of `[0, domain)` that `seed` keys, at each of `indices`
/// in turn: `window` at scattered positions, so a row anywhere in the frame
/// -- a parent a child points at -- takes the index the whole frame gives
/// it there. Refuses an index the domain does not hold, naming both.
pub fn at(domain: u64, seed: u64, indices: &[u64]) -> Result<Vec<u64>, String> {
    if let Some(&bad) = indices.iter().find(|&&i| i >= domain) {
        return Err(format!(
            "index {bad} is outside a permutation of {domain} distinct indices"
        ));
    }
    if indices.is_empty() {
        return Ok(Vec::new());
    }
    let permutation = Permutation::new(domain as u128, seed);
    Ok(indices
        .par_iter()
        .with_min_len(PAR_MIN)
        .map(|&i| permutation.apply(i as u128) as u64)
        .collect())
}

/// Positions a parallel map takes per task: below it a task costs more
/// than the work it would share.
const PAR_MIN: usize = 4_096;

#[inline]
pub(crate) fn uniform_key(seed: u64) -> u64 {
    mix(seed ^ 0xA076_1D64_78BD_642F)
}

/// A uniform index into `[0, size)` for one position, keyed by `seed`
/// through `uniform_key`: a function of the seed and the position alone, so
/// a slot anywhere in the frame draws the index the whole frame draws there
/// -- a pick with replacement, which a permutation cannot give. A mixed
/// 64-bit hash scaled by multiply-and-shift, so each index is within
/// `size / 2^64` of uniform.
#[inline]
pub(crate) fn uniform(key: u64, position: u64, size: u64) -> u64 {
    let h = mix(key ^ mix(position.wrapping_add(0x9E37_79B9_7F4A_7C15)));
    ((h as u128 * size as u128) >> 64) as u64
}

/// Each of `slots`' parent in a forest laid out level by level: level `j`
/// holds `sizes[j]` slots, numbered on from the levels above, beneath
/// `roots` ultimate parents. A parent is a reference index -- a root's,
/// `0..roots`, or `roots + slot` of a slot one level up -- picked with
/// replacement by `uniform`'s draw keyed by `seed` and the slot, so any
/// slot anywhere takes the parent the whole forest gives it. The first
/// `roots` slots of level 1 take one root each, so every root has a child.
///
/// `internal`, when not empty, fixes which slots have children by position
/// (2.3): it gives, for each level `1..depth-1`, how many of its first
/// slots are internal. A slot below picks among those alone, and the first
/// of them in its level take one each in order, as level 1 takes the roots
/// -- so every internal slot has a child and no other slot does. Empty, a
/// slot past level 1 picks anywhere in the level above (2.2's layout).
pub fn forest_parents(
    seed: u64,
    slots: &[u64],
    sizes: &[u64],
    roots: u64,
    internal: &[u64],
) -> Result<Vec<u64>, String> {
    let forest = Forest::new(sizes, roots, internal)?;
    if let Some(&bad) = slots.iter().find(|&&s| s >= forest.total) {
        return Err(format!(
            "slot {bad} is outside a forest of {} slots",
            forest.total
        ));
    }
    let key = uniform_key(seed);
    Ok(slots
        .par_iter()
        .with_min_len(PAR_MIN)
        .map(|&slot| forest.parent_of(key, slot))
        .collect())
}

/// A forest's levels: their ends (`sizes`' running sums), and for each
/// level the parents a slot of it picks among -- the first `parents[j]`
/// references of the level above, the roots for level 1.
struct Forest {
    ends: Vec<u64>,
    parents: Vec<u64>,
    /// Whether the first slots of every level take one parent each
    /// (`internal` given), or only level 1's (2.2's layout).
    positional: bool,
    roots: u64,
    total: u64,
}

impl Forest {
    /// The forest, or why there is none: no root, no level, an empty one,
    /// or internal counts that leave a slot without a child or a parent.
    fn new(sizes: &[u64], roots: u64, internal: &[u64]) -> Result<Self, String> {
        if roots == 0 || sizes.is_empty() || sizes.contains(&0) {
            return Err("a forest needs a root and a slot at every level".into());
        }
        let mut ends = Vec::with_capacity(sizes.len());
        let mut total = 0u64;
        for &size in sizes {
            total = total
                .checked_add(size)
                .ok_or_else(|| "a forest holds more slots than a u64 counts".to_string())?;
            ends.push(total);
        }
        let positional = !internal.is_empty();
        if positional && internal.len() + 1 != sizes.len() {
            return Err(format!(
                "a forest of {} levels has {} internal counts, not {}",
                sizes.len(),
                internal.len(),
                sizes.len() - 1
            ));
        }
        if roots > sizes[0] {
            return Err(format!(
                "{roots} roots need as many slots at level 1, which holds {}",
                sizes[0]
            ));
        }
        let mut parents = vec![roots];
        for (j, &count) in internal.iter().enumerate() {
            // Level `j + 1` holds `count` internal slots, each the parent
            // of one of the first `count` slots of level `j + 2`.
            if count == 0 || count > sizes[j] || count > sizes[j + 1] {
                return Err(format!(
                    "level {} cannot hold {count} internal slots: it holds {}, \
                     and the level below {}",
                    j + 1,
                    sizes[j],
                    sizes[j + 1]
                ));
            }
            parents.push(count);
        }
        if !positional {
            parents.extend_from_slice(&sizes[..sizes.len() - 1]);
        }
        Ok(Forest {
            ends,
            parents,
            positional,
            roots,
            total,
        })
    }

    /// `slot`'s parent, as `forest_parents` describes it.
    #[inline]
    fn parent_of(&self, key: u64, slot: u64) -> u64 {
        let level = self.ends.partition_point(|&end| end <= slot);
        let start = if level >= 1 { self.ends[level - 1] } else { 0 };
        let choices = self.parents[level];
        let position = slot - start;
        let pick = if (level == 0 || self.positional) && position < choices {
            position
        } else {
            uniform(key, slot, choices)
        };
        if level == 0 {
            pick
        } else {
            let above_start = if level >= 2 { self.ends[level - 2] } else { 0 };
            self.roots + above_start + pick
        }
    }
}

/// Rows `start..start + m` of a forest of `sizes` slots per level beneath
/// `roots` ultimate parents, the rows taking slots through the permutation
/// `rows_seed` keys: each row's child reference index (`roots + slot`),
/// then each row's parent (`forest_parents`, keyed by `parent_seed`), as
/// one run of `2 * m`. `permuted_at` then `forest_parents` over the same
/// rows, in one parallel pass with nothing in between. Refuses rows past
/// the forest's slots.
pub fn forest_window(
    rows_seed: u64,
    parent_seed: u64,
    sizes: &[u64],
    roots: u64,
    internal: &[u64],
    start: u64,
    m: u64,
) -> Result<Vec<u64>, String> {
    let forest = Forest::new(sizes, roots, internal)?;
    let n = forest.total;
    if start.checked_add(m).is_none_or(|end| end > n) {
        return Err(format!(
            "rows {start}..{} are outside a forest of {n} slots",
            start.saturating_add(m)
        ));
    }
    let m = m as usize;
    let mut out = vec![0u64; 2 * m];
    if m == 0 {
        return Ok(out);
    }
    let permutation = Permutation::new(n as u128, rows_seed);
    let key = uniform_key(parent_seed);
    let (children, parents) = out.split_at_mut(m);
    children
        .par_chunks_mut(PAR_MIN)
        .zip(parents.par_chunks_mut(PAR_MIN))
        .enumerate()
        .for_each(|(c, (kids, pars))| {
            let mut slots = vec![0u128; kids.len()];
            permutation.apply_run(start as u128 + (c * PAR_MIN) as u128, &mut slots);
            for ((kid, par), &slot) in kids.iter_mut().zip(pars.iter_mut()).zip(&slots) {
                let slot = slot as u64;
                *kid = roots + slot;
                *par = forest.parent_of(key, slot);
            }
        });
    Ok(out)
}

/// A positional forest's slots by role: which of each level's first slots
/// have children (`internal`, as `forest_parents` takes it), and each other
/// slot's rank among the slots without children, level by level.
struct Leaves {
    starts: Vec<u64>,
    before: Vec<u64>,
    ends: Vec<u64>,
    internal: Vec<u64>,
    leaves: u64,
    total: u64,
}

impl Leaves {
    fn new(sizes: &[u64], internal: &[u64]) -> Result<Self, String> {
        if sizes.is_empty() || sizes.contains(&0) || internal.len() + 1 != sizes.len() {
            return Err(format!(
                "a forest of {} levels needs a slot at each, and {} internal counts",
                sizes.len(),
                sizes.len().saturating_sub(1)
            ));
        }
        let (mut starts, mut before, mut ends) = (Vec::new(), Vec::new(), Vec::new());
        let (mut total, mut leaves) = (0u64, 0u64);
        for (level, &size) in sizes.iter().enumerate() {
            let inner = internal.get(level).copied().unwrap_or(0);
            if inner > size {
                return Err(format!(
                    "level {} holds {size} slots, not {inner} internal ones",
                    level + 1
                ));
            }
            starts.push(total);
            before.push(leaves);
            total = total
                .checked_add(size)
                .ok_or_else(|| "a forest holds more slots than a u64 counts".to_string())?;
            leaves += size - inner;
            ends.push(total);
        }
        let mut internal = internal.to_vec();
        internal.push(0);
        Ok(Leaves {
            starts,
            before,
            ends,
            internal,
            leaves,
            total,
        })
    }

    /// `slot`'s rank among the slots without children, or -- for a slot
    /// with children -- `Err` of its rank among those.
    #[inline]
    fn rank(&self, slot: u64) -> Result<u64, u64> {
        let level = self.ends.partition_point(|&end| end <= slot);
        let position = slot - self.starts[level];
        let inner = self.internal[level];
        if position < inner {
            Err(self.starts[level] - self.before[level] + position)
        } else {
            Ok(self.before[level] + position - inner)
        }
    }

    /// `counts`' running ends, once they are known to share out the leaves.
    fn runs(&self, counts: &[u64]) -> Result<Vec<u64>, String> {
        let mut runs = Vec::with_capacity(counts.len());
        let mut shared = 0u64;
        for &count in counts {
            shared = shared.saturating_add(count);
            runs.push(shared);
        }
        if shared != self.leaves {
            return Err(format!(
                "the kinds share out {shared} slots, and the forest has {} \
                 without children",
                self.leaves
            ));
        }
        Ok(runs)
    }

    fn check(&self, slots: &[u64]) -> Result<(), String> {
        match slots.iter().find(|&&s| s >= self.total) {
            Some(&bad) => Err(format!(
                "slot {bad} is outside a forest of {} slots",
                self.total
            )),
            None => Ok(()),
        }
    }
}

/// Each of `slots`' kind in a forest whose slots with children are fixed by
/// position (`internal`, as `forest_parents` takes it), as an index into the
/// kind's values: `internal_index` for a slot with children, and for any
/// other the value whose run of `counts` holds the keyed permutation of its
/// rank among the slots without children, level by level. `counts` share
/// out those slots exactly, so each value takes its count, and a slot's
/// kind is a function of the slot and `seed` alone.
pub fn forest_kinds(
    seed: u64,
    slots: &[u64],
    sizes: &[u64],
    internal: &[u64],
    counts: &[u64],
    internal_index: u32,
) -> Result<Vec<u32>, String> {
    let forest = Leaves::new(sizes, internal)?;
    let runs = forest.runs(counts)?;
    forest.check(slots)?;
    let permutation = Permutation::new(forest.leaves as u128, seed);
    Ok(slots
        .par_iter()
        .with_min_len(PAR_MIN)
        .map(|&slot| match forest.rank(slot) {
            Err(_) => internal_index,
            Ok(rank) => {
                let drawn = permutation.apply(rank as u128) as u64;
                runs.partition_point(|&end| end <= drawn) as u32
            }
        })
        .collect())
}

/// Each of `refs`' side of a positional forest, and its rank there: a
/// reference to a root or a slot with children is on the parent side, as
/// is a slot without children whose kind (`forest_kinds`' with this `seed`,
/// `counts` and `internal_index`) is the internal one; every other slot is
/// a leaf. Ranks are dense on each side, from the reference alone: the
/// roots, then the slots with children level by level, then the internal
/// kind's leaves; the leaves by their kind's draw, the internal kind's run
/// passed over. Empty `counts` is a forest without a kind, its leaves
/// ranked level by level. `refs` number the roots, then the slots.
///
/// Returned split: the parent side's ranks and the leaves' ranks, each in
/// `refs`' order, and for each of `refs` its place in the two run end to
/// end -- so the values each side's ranks map to, concatenated, gather
/// into `refs`' order at once.
pub fn forest_sides(
    seed: u64,
    refs: &[u64],
    sizes: &[u64],
    roots: u64,
    internal: &[u64],
    counts: &[u64],
    internal_index: u32,
) -> Result<Sides, String> {
    if u32::try_from(refs.len()).is_err() {
        return Err(format!(
            "{} references are more than a gather takes",
            refs.len()
        ));
    }
    let forest = Leaves::new(sizes, internal)?;
    let total = forest
        .total
        .checked_add(roots)
        .ok_or("too many references")?;
    if let Some(&bad) = refs.iter().find(|&&r| r >= total) {
        return Err(format!("reference {bad} is outside a forest of {total}"));
    }
    let inner: u64 = internal.iter().sum();
    let (lo, hi) = if counts.is_empty() {
        (forest.leaves, forest.leaves)
    } else {
        let runs = forest.runs(counts)?;
        let i = internal_index as usize;
        if i >= runs.len() {
            return Err(format!("kind {i} is not one of {} kinds", runs.len()));
        }
        (if i == 0 { 0 } else { runs[i - 1] }, runs[i])
    };
    let permutation = Permutation::new(forest.leaves as u128, seed);
    let keyed = !counts.is_empty();
    let pairs: Vec<(bool, u64)> = refs
        .par_iter()
        .with_min_len(PAR_MIN)
        .map(|&r| {
            if r < roots {
                return (true, r);
            }
            match forest.rank(r - roots) {
                Err(rank) => (true, roots + rank),
                Ok(rank) if !keyed => (false, rank),
                Ok(rank) => {
                    let drawn = permutation.apply(rank as u128) as u64;
                    if (lo..hi).contains(&drawn) {
                        (true, roots + inner + drawn - lo)
                    } else if drawn >= hi {
                        (false, drawn - (hi - lo))
                    } else {
                        (false, drawn)
                    }
                }
            }
        })
        .collect();
    Ok(split(&pairs))
}

/// `pairs` split by side, chunk by chunk in parallel: each chunk's count on
/// the parent side, their running sums, then every chunk writing its own
/// stretch of each side and of the order.
fn split(pairs: &[(bool, u64)]) -> Sides {
    let chunks: Vec<&[(bool, u64)]> = pairs.chunks(PAR_MIN).collect();
    let counts: Vec<usize> = chunks
        .par_iter()
        .map(|chunk| chunk.iter().filter(|(side, _)| *side).count())
        .collect();
    let on_parent: usize = counts.iter().sum();
    let mut parents = vec![0u64; on_parent];
    let mut leaves = vec![0u64; pairs.len() - on_parent];
    let mut order = vec![0u32; pairs.len()];
    // Each chunk's stretch of the three, cut in turn from the whole.
    let mut jobs = Vec::with_capacity(chunks.len());
    let (mut p_rest, mut l_rest) = (parents.as_mut_slice(), leaves.as_mut_slice());
    let (mut p_at, mut l_at) = (0usize, on_parent);
    for ((chunk, &count), out) in chunks.iter().zip(&counts).zip(order.chunks_mut(PAR_MIN)) {
        let (p, rest) = std::mem::take(&mut p_rest).split_at_mut(count);
        let (l, rest_l) = std::mem::take(&mut l_rest).split_at_mut(chunk.len() - count);
        p_rest = rest;
        l_rest = rest_l;
        jobs.push((*chunk, p, l, out, p_at, l_at));
        p_at += count;
        l_at += chunk.len() - count;
    }
    jobs.into_par_iter()
        .for_each(|(chunk, p, l, out, p_at, l_at)| {
            let (mut i, mut j) = (0usize, 0usize);
            for (&(side, rank), at) in chunk.iter().zip(out.iter_mut()) {
                if side {
                    p[i] = rank;
                    *at = (p_at + i) as u32;
                    i += 1;
                } else {
                    l[j] = rank;
                    *at = (l_at + j) as u32;
                    j += 1;
                }
            }
        });
    Sides {
        parents,
        leaves,
        order,
    }
}

/// `forest_sides`' split of a run of references.
#[derive(Debug)]
pub struct Sides {
    pub parents: Vec<u64>,
    pub leaves: Vec<u64>,
    pub order: Vec<u32>,
}

/// Positions `start..start + n` of the permutation of a product space --
/// every combination of members with `sizes` values each -- that `seed`
/// keys, decoded into one index per member, the first member varying
/// slowest. Distinct positions give distinct combinations, so a composite
/// key drawn this way is distinct over the whole frame, and a window takes
/// the combinations the whole frame takes there.
pub fn composite_window(
    sizes: &[u64],
    seed: u64,
    start: u64,
    n: u64,
) -> Result<Vec<Vec<u64>>, String> {
    let domain = sizes
        .iter()
        .try_fold(1u128, |total, &size| total.checked_mul(size as u128))
        .ok_or("the members' combinations number more than 2^128")?;
    let end = (start as u128) + (n as u128);
    if end > domain {
        return Err(format!(
            "rows {start}..{end} need {end} distinct combinations, but the members take {domain}"
        ));
    }
    let mut members: Vec<Vec<u64>> = sizes
        .iter()
        .map(|_| Vec::with_capacity(n as usize))
        .collect();
    if n == 0 {
        return Ok(members);
    }
    let permutation = Permutation::new(domain, seed);
    let mut positions = vec![0u128; n as usize];
    permutation.apply_run(start as u128, &mut positions);
    for mut position in positions {
        for (member, &size) in members.iter_mut().zip(sizes).rev() {
            member.push((position % size as u128) as u64);
            position /= size as u128;
        }
    }
    Ok(members)
}

/// The splitmix64 finaliser: every input bit reaches every output bit.
#[inline]
pub(crate) fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `uniform` over many positions, as a test reads it.
    /// A uniform index into `[0, size)` for each of `positions`, keyed by
    /// `seed`: a function of the seed and the position alone, so a row anywhere
    /// in the frame draws the index the whole frame draws there -- a parent
    /// chosen with replacement, which a permutation cannot give. A mixed 64-bit
    /// hash scaled by multiply-and-shift, so each index is within `size / 2^64`
    /// of uniform. Refuses an empty range for any position.
    fn uniform_at(seed: u64, positions: &[u64], size: u64) -> Result<Vec<u64>, String> {
        if size == 0 && !positions.is_empty() {
            return Err("a uniform index needs a range of at least one value".into());
        }
        let key = uniform_key(seed);
        Ok(positions
            .par_iter()
            .with_min_len(PAR_MIN)
            .map(|&p| uniform(key, p, size))
            .collect())
    }

    #[test]
    fn a_forest_window_is_the_permutation_then_the_parents() {
        let sizes = [5u64, 40, 3_000, 20_000];
        let n: u64 = sizes.iter().sum();
        let roots = 3;
        let rows: Vec<u64> = (0..n).collect();
        let slots = at(n, 11, &rows).unwrap();
        let parents = forest_parents(12, &slots, &sizes, roots, &[]).unwrap();
        let whole = forest_window(11, 12, &sizes, roots, &[], 0, n).unwrap();
        let m = n as usize;
        let kids: Vec<u64> = slots.iter().map(|s| s + roots).collect();
        assert_eq!(whole[..m], kids[..]);
        assert_eq!(whole[m..], parents[..]);
        // A window off the chunk grid is the whole frame's slice there.
        let part = forest_window(11, 12, &sizes, roots, &[], 4_999, 7_001).unwrap();
        assert_eq!(part[..7_001], kids[4_999..12_000]);
        assert_eq!(part[7_001..], parents[4_999..12_000]);
        assert!(forest_window(11, 12, &sizes, roots, &[], n - 1, 2).is_err());
        assert!(forest_window(11, 12, &sizes, 0, &[], 0, 1).is_err());
    }

    #[test]
    fn a_composite_window_is_distinct_and_the_whole_spaces_slice() {
        let sizes = [3u64, 1, 7, 5];
        let all = composite_window(&sizes, 9, 0, 105).unwrap();
        let mut seen: Vec<(u64, u64, u64, u64)> = (0..105)
            .map(|i| (all[0][i], all[1][i], all[2][i], all[3][i]))
            .collect();
        for (k, member) in all.iter().enumerate() {
            assert!(member.iter().all(|&v| v < sizes[k]));
        }
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 105, "every combination, once");
        let part = composite_window(&sizes, 9, 40, 30).unwrap();
        for k in 0..sizes.len() {
            assert_eq!(part[k], all[k][40..70]);
        }
        assert!(composite_window(&sizes, 9, 100, 6).is_err());
        // Two members of 2^64 values: a space past 2^64.
        let wide = composite_window(&[u64::MAX, u64::MAX], 3, 0, 1000).unwrap();
        assert_eq!(wide[0].len(), 1000);
    }
    use std::collections::HashSet;

    fn image(domain: u128, seed: u64) -> Vec<u128> {
        let p = Permutation::new(domain, seed);
        (0..domain).map(|i| p.apply(i)).collect()
    }

    #[test]
    fn it_is_a_bijection_on_every_small_domain() {
        for domain in (1..=300).chain([1_000, 4_095, 4_096, 4_097, 65_537]) {
            for seed in [0, 1, 42, u64::MAX] {
                let mut out = image(domain, seed);
                out.sort_unstable();
                assert!(
                    out.iter().copied().eq(0..domain),
                    "domain {domain}, seed {seed} is not a permutation"
                );
            }
        }
    }

    #[test]
    fn a_seed_is_a_different_permutation() {
        assert_ne!(image(1_000, 1), image(1_000, 2));
        assert_eq!(image(1_000, 7), image(1_000, 7));
    }

    #[test]
    fn it_is_not_close_to_the_identity() {
        let out = image(10_000, 3);
        let fixed = out
            .iter()
            .enumerate()
            .filter(|(i, v)| *i as u128 == **v)
            .count();
        assert!(fixed < 10, "{fixed} fixed points");
        let rising = out.windows(2).filter(|w| w[1] == w[0] + 1).count();
        assert!(rising < 10, "{rising} runs of consecutive outputs");
    }

    #[test]
    fn a_prefix_of_the_rows_spreads_over_the_domain() {
        // The first tenth of the rows, bucketed into tenths of the domain: a
        // chi-squared statistic well inside what 9 degrees of freedom allow.
        let domain = 100_000u128;
        let p = Permutation::new(domain, 11);
        let mut buckets = [0f64; 10];
        for r in 0..domain / 10 {
            buckets[(p.apply(r) * 10 / domain) as usize] += 1.0;
        }
        let expected = (domain / 100) as f64;
        let chi2: f64 = buckets
            .iter()
            .map(|b| (b - expected).powi(2) / expected)
            .sum();
        assert!(chi2 < 30.0, "chi-squared {chi2} over {buckets:?}");
    }

    #[test]
    fn neighbouring_rows_are_not_neighbouring_values() {
        // At four rounds, over an odd and an even bit width and a domain just
        // past a power of two (the longest walks): consecutive rows'
        // values are uncorrelated, and as rarely close as chance says.
        for domain in [1u128 << 20, (1 << 21) - 7, (1 << 17) + 1, 10_000_019] {
            for seed in [1, 99] {
                let p = Permutation::new(domain, seed);
                let rows = 200_000.min(domain) as usize;
                let v: Vec<f64> = (0..rows as u128)
                    .map(|r| p.apply(r) as f64 / domain as f64)
                    .collect();
                let mean = v.iter().sum::<f64>() / rows as f64;
                let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
                let cov: f64 = v.windows(2).map(|w| (w[0] - mean) * (w[1] - mean)).sum();
                let r = cov / var;
                assert!(
                    r.abs() < 5.0 / (rows as f64).sqrt(),
                    "domain {domain}, seed {seed}: serial correlation {r}"
                );
                // |a - b| < 1% of the domain: about 2% of independent pairs.
                let close = v.windows(2).filter(|w| (w[0] - w[1]).abs() < 0.01).count();
                let expected = 0.0199 * (rows - 1) as f64;
                assert!(
                    (close as f64 - expected).abs() < 6.0 * expected.sqrt(),
                    "domain {domain}, seed {seed}: {close} close pairs, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn a_walk_takes_under_two_steps_on_average() {
        // The worst case, a domain one past a power of two: 2^bits < 2 * domain.
        let domain = (1u128 << 20) + 1;
        let p = Permutation::new(domain, 3);
        let mut steps = 0u64;
        for r in 0..100_000u64 {
            let mut x = r;
            loop {
                steps += 1;
                let mut left = x >> p.low;
                let mut right = x & mask64(p.low);
                for [first, second] in p.keys.as_chunks::<2>().0 {
                    left ^= mix(right ^ first) & mask64(p.high);
                    right ^= mix(left ^ second) & mask64(p.low);
                }
                x = (left << p.low) | right;
                if (x as u128) < domain {
                    break;
                }
            }
            assert_eq!(x as u128, p.apply(r as u128));
        }
        assert!(
            steps < 200_000 * 101 / 100,
            "{steps} steps for 100,000 rows"
        );
    }

    #[test]
    fn a_window_is_the_whole_ranges_slice() {
        let whole = window(1_000, 9, 0, 1_000).unwrap();
        let mut sorted = whole.clone();
        sorted.sort_unstable();
        assert!(sorted.into_iter().eq(0..1_000));
        for (start, n) in [(0, 10), (17, 100), (990, 10), (500, 0)] {
            let part = window(1_000, 9, start, n).unwrap();
            assert_eq!(
                part,
                whole[start as usize..(start + n) as usize],
                "{start}+{n}"
            );
        }
    }

    #[test]
    fn at_scattered_indices_is_the_window_gathered() {
        // Narrow and wide domains, indices in any order and repeated.
        for domain in [1u64, 2, 1_000, 1 << 40, u64::MAX] {
            let n = domain.min(500);
            let whole = window(domain, 7, 0, n).unwrap();
            let indices: Vec<u64> = (0..n).rev().chain([0, n / 2, 0]).collect();
            let got = at(domain, 7, &indices).unwrap();
            let want: Vec<u64> = indices.iter().map(|&i| whole[i as usize]).collect();
            assert_eq!(got, want, "domain {domain}");
        }
        // Far into a wide domain, against a window that starts there.
        let start = (1u64 << 40) - 5;
        let tail = window(1 << 40, 3, start, 5).unwrap();
        let got = at(1 << 40, 3, &[start + 4, start]).unwrap();
        assert_eq!(got, vec![tail[4], tail[0]]);
    }

    #[test]
    fn a_uniform_index_is_a_function_of_the_position_and_spread_evenly() {
        let positions: Vec<u64> = (0..200_000).collect();
        let all = uniform_at(5, &positions, 7).unwrap();
        assert!(all.iter().all(|&v| v < 7));
        // The same position draws the same index wherever it is asked for.
        let scattered = uniform_at(5, &[199_999, 3, 3, 100_000], 7).unwrap();
        assert_eq!(scattered, vec![all[199_999], all[3], all[3], all[100_000]]);
        // Even within 2% for each value, and another seed draws otherwise.
        let mut counts = [0usize; 7];
        all.iter().for_each(|&v| counts[v as usize] += 1);
        let expected = positions.len() as f64 / 7.0;
        assert!(
            counts
                .iter()
                .all(|&c| (c as f64 - expected).abs() < 0.02 * expected),
            "{counts:?}"
        );
        assert_ne!(
            uniform_at(6, &positions[..64], 7).unwrap(),
            all[..64].to_vec()
        );
        assert!(uniform_at(5, &[1], 0).is_err());
        assert!(uniform_at(5, &[], 0).unwrap().is_empty());
    }

    #[test]
    fn a_forests_parents_are_each_slots_pick_in_the_level_above() {
        let sizes = [5u64, 12, 40];
        let roots = 3;
        let slots: Vec<u64> = (0..57).collect();
        let parents = forest_parents(9, &slots, &sizes, roots, &[]).unwrap();
        for (&slot, &parent) in slots.iter().zip(&parents) {
            if slot < 5 {
                // Level 1 points at a root; its first `roots` slots, one each.
                assert!(parent < roots);
                if slot < roots {
                    assert_eq!(parent, slot);
                }
            } else if slot < 17 {
                assert!((roots..roots + 5).contains(&parent), "{slot} -> {parent}");
            } else {
                assert!(
                    (roots + 5..roots + 17).contains(&parent),
                    "{slot} -> {parent}"
                );
            }
        }
        // A slot asked for anywhere, in any order, takes the same parent.
        let scattered = forest_parents(9, &[56, 0, 20, 56], &sizes, roots, &[]).unwrap();
        assert_eq!(
            scattered,
            vec![parents[56], parents[0], parents[20], parents[56]]
        );
        // Past level 1, the pick is `uniform`'s in the level above.
        let above = uniform_at(9, &[20], 12).unwrap()[0];
        assert_eq!(parents[20], roots + 5 + above);
        assert!(forest_parents(9, &[57], &sizes, roots, &[]).is_err());
        assert!(forest_parents(9, &[0], &sizes, 0, &[]).is_err());
    }

    #[test]
    fn a_positional_forest_gives_children_to_its_internal_slots_alone() {
        let sizes = [4u64, 10, 30];
        let roots = 2;
        let internal = [3u64, 8];
        let slots: Vec<u64> = (0..44).collect();
        let parents = forest_parents(5, &slots, &sizes, roots, &internal).unwrap();
        let mut children = vec![0usize; (roots + 44) as usize];
        for &parent in &parents {
            children[parent as usize] += 1;
        }
        // Every root and internal slot has a child, and no other slot does:
        // level 1's first 3 slots, level 2's first 8.
        let internal_refs: Vec<u64> = (0..roots)
            .chain(roots..roots + 3)
            .chain(roots + 4..roots + 12)
            .collect();
        for (reference, &count) in children.iter().enumerate() {
            let has = internal_refs.contains(&(reference as u64));
            assert_eq!(count > 0, has, "reference {reference} has {count}");
        }
        // The first slots of a level take one internal slot each, in order.
        assert_eq!(&parents[4..7], &[roots, roots + 1, roots + 2]);
        assert_eq!(parents[14..22], (roots + 4..roots + 12).collect::<Vec<_>>());
        // The window agrees with the parents, and a window anywhere with it.
        let whole = forest_window(3, 5, &sizes, roots, &internal, 0, 44).unwrap();
        let part = forest_window(3, 5, &sizes, roots, &internal, 7, 20).unwrap();
        assert_eq!(&part[..20], &whole[7..27]);
        assert_eq!(&part[20..], &whole[44 + 7..44 + 27]);
        // Without internal counts, the layout is 2.2's.
        let plain = forest_parents(5, &slots, &sizes, roots, &[]).unwrap();
        assert_eq!(&plain[..4], &parents[..4]);
        assert!(forest_parents(5, &slots, &sizes, roots, &[3]).is_err());
        assert!(forest_parents(5, &slots, &sizes, roots, &[5, 8]).is_err());
        assert!(forest_parents(5, &slots, &sizes, roots, &[3, 0]).is_err());
        assert!(forest_parents(5, &slots, &sizes, 5, &[3, 8]).is_err());
    }

    #[test]
    fn a_forests_kinds_are_internal_or_in_exact_shares() {
        let sizes = [4u64, 10, 30];
        let internal = [3u64, 8];
        let slots: Vec<u64> = (0..44).collect();
        // 33 slots without children: 20 of kind 0, 10 of kind 1, 3 of kind 2.
        let kinds = forest_kinds(4, &slots, &sizes, &internal, &[20, 10, 3], 2).unwrap();
        let internal_slots: Vec<u64> = (0..3).chain(4..12).collect();
        let mut tally = [0usize; 3];
        for (&slot, &kind) in slots.iter().zip(&kinds) {
            if internal_slots.contains(&slot) {
                assert_eq!(kind, 2);
            } else {
                tally[kind as usize] += 1;
            }
        }
        assert_eq!(tally, [20, 10, 3]);
        let scattered = forest_kinds(4, &[40, 0, 13], &sizes, &internal, &[20, 10, 3], 2);
        assert_eq!(scattered.unwrap(), vec![kinds[40], kinds[0], kinds[13]]);
        assert!(forest_kinds(4, &slots, &sizes, &internal, &[20, 10], 2).is_err());
        assert!(forest_kinds(4, &[44], &sizes, &internal, &[20, 10, 3], 2).is_err());
        assert!(forest_kinds(4, &slots, &sizes, &[3], &[20, 10, 3], 2).is_err());
    }

    #[test]
    fn a_forests_sides_rank_each_densely_and_agree_with_its_kinds() {
        let (sizes, internal, counts) = ([4u64, 10, 30], [3u64, 8], [20u64, 10, 3]);
        let roots = 2u64;
        let refs: Vec<u64> = (0..46).collect();
        let sides = forest_sides(4, &refs, &sizes, roots, &internal, &counts, 2).unwrap();
        let slots: Vec<u64> = (0..44).collect();
        let kinds = forest_kinds(4, &slots, &sizes, &internal, &counts, 2).unwrap();
        // Two roots, 3 + 8 slots with children and 3 empty internal leaves.
        let on_parent: Vec<usize> = (0..46).filter(|&r| r < 2 || kinds[r - 2] == 2).collect();
        assert_eq!(sides.parents.len(), on_parent.len());
        for (r, &at) in sides.order.iter().enumerate() {
            assert_eq!((at as usize) < 16, on_parent.contains(&r), "reference {r}");
        }
        let mut parents = sides.parents.clone();
        let mut leaves = sides.leaves.clone();
        parents.sort_unstable();
        leaves.sort_unstable();
        assert_eq!(parents, (0..16).collect::<Vec<u64>>());
        assert_eq!(leaves, (0..30).collect::<Vec<u64>>());
        // The roots, then the slots with children in order.
        assert_eq!(&sides.parents[..5], &[0, 1, 2, 3, 4]);
        // Each reference's rank, wherever it sits in the run.
        let rank = |s: &Sides, i: usize| {
            let at = s.order[i] as usize;
            if at < s.parents.len() {
                s.parents[at]
            } else {
                s.leaves[at - s.parents.len()]
            }
        };
        let scattered =
            forest_sides(4, &[45, 0, 13], &sizes, roots, &internal, &counts, 2).unwrap();
        for (i, r) in [45usize, 0, 13].into_iter().enumerate() {
            assert_eq!(rank(&scattered, i), rank(&sides, r));
        }
        // Without a kind, every slot without children is a leaf, in order.
        let plain = forest_sides(4, &refs, &sizes, roots, &internal, &[], 0).unwrap();
        assert_eq!(plain.parents.len(), 13);
        assert_eq!(rank(&plain, 45), 32);
        assert!(forest_sides(4, &[46], &sizes, roots, &internal, &[], 0).is_err());
        assert!(forest_sides(4, &refs, &sizes, roots, &internal, &counts, 3).is_err());
    }

    #[test]
    fn at_an_index_past_the_domain_is_refused() {
        let err = at(100, 1, &[3, 100]).unwrap_err();
        assert!(
            err.contains("index 100") && err.contains("100 distinct"),
            "{err}"
        );
        assert!(at(0, 1, &[]).unwrap().is_empty());
    }

    #[test]
    fn a_window_past_the_domain_is_refused() {
        let err = window(100, 1, 90, 20).unwrap_err();
        assert!(
            err.contains("110 distinct") && err.contains("holds 100"),
            "{err}"
        );
        assert!(window(0, 1, 0, 0).unwrap().is_empty());
    }

    #[test]
    fn the_narrow_path_is_the_wide_one_bit_for_bit() {
        // Every domain width up to 2^64, each edge of it, several seeds: the
        // 64-bit network must give exactly what the 128-bit one gives, or a
        // unique column's seeded values would move.
        let mut domains: Vec<u128> = (1..=64)
            .flat_map(|b| {
                let p = 1u128 << b;
                [p - 1, p, p + 1]
            })
            .filter(|d| *d <= 1u128 << 64)
            .collect();
        domains.extend([1, 2, 3, 1_000, 65_537, 100_000_000]);
        for domain in domains {
            for seed in [0, 7, u64::MAX] {
                let p = Permutation::new(domain, seed);
                assert!(p.high <= 32, "domain {domain} takes the narrow path");
                let step = (domain / 997).max(1);
                let mut i = 0u128;
                while i < domain.min(5_000 * step) {
                    assert_eq!(
                        p.apply_narrow(i as u64) as u128,
                        p.apply_wide(i),
                        "domain {domain}, seed {seed}, index {i}"
                    );
                    i += step;
                }
                let last = domain - 1;
                assert_eq!(p.apply_narrow(last as u64) as u128, p.apply_wide(last));
            }
        }
    }

    #[test]
    fn a_run_is_apply_one_index_at_a_time() {
        for domain in [
            1u128,
            2,
            3,
            1_000,
            (1 << 20) + 1,
            10_000_000_000,
            1 << 64,
            (1 << 70) + 9,
        ] {
            let p = Permutation::new(domain, 17);
            let n = (RUN * 3 + 5).min(domain as usize);
            let first = (domain - n as u128) / 2;
            let mut out = vec![0u128; n];
            p.apply_run(first, &mut out);
            for (i, v) in out.iter().enumerate() {
                assert_eq!(*v, p.apply(first + i as u128), "domain {domain}, index {i}");
            }
        }
    }

    #[test]
    fn the_widest_domains_stay_in_range_and_distinct() {
        for domain in [1u128 << 64, u128::MAX, (1u128 << 100) + 3] {
            let p = Permutation::new(domain, 5);
            let out: HashSet<u128> = (0..10_000u128).map(|i| p.apply(i)).collect();
            assert_eq!(out.len(), 10_000);
            assert!(out.iter().all(|v| *v < domain));
        }
    }
}
