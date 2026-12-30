//! A foreign key that gives every parent a child: which rows are whose.
//!
//! Each parent takes one child, and the rest are shared out evenly at
//! random: the counts of a multinomial draw, exact, from memory in
//! proportion to the parents and not the rows (`starts`). The children of
//! parent `p` are then the ranks `starts[p]..starts[p + 1]`, and a row's
//! rank is its place in a keyed permutation of the frame's rows. So a row's
//! parent depends on its position alone, any window of rows is the whole
//! frame's there, and a parent knows how many children it has without a row
//! being drawn. Ranks past the last parent's are the rows with no parent.

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;

use crate::permute::{self, Permutation, mix};
use crate::samplers::{Poisson, Portable};

/// Parents counted per task, each task from its own generator.
const PARENTS: usize = 16_384;

/// Rows placed per task.
const ROWS: usize = 8_192;

/// Rows ranked together.
const RUN: usize = 256;

/// Where each parent's children start among `children` ranks, and, last,
/// where they end: every parent one, and the rest by a uniform draw each.
///
/// Independent Poisson counts are, given their sum, a multinomial draw of
/// that sum. So most of the rest is drawn as Poissons whose mean is held
/// five deviations short of it, and what they leave is drawn one at a time.
/// The one time in millions they overshoot, they are drawn again.
pub fn starts(parents: u64, children: u64, seed: u64) -> Result<Vec<u64>, String> {
    let Some(rest) = children.checked_sub(parents).filter(|_| parents > 0) else {
        return Err(format!(
            "{children} children cannot give each of {parents} parents one"
        ));
    };
    let mean = (rest as f64 - 5.0 * (rest as f64).sqrt()) / parents as f64;
    let mut counts = vec![1u64; parents as usize];
    let mut left = rest;
    if let Some(poisson) = (mean > 0.0)
        .then(|| Poisson::new::<Portable>(mean))
        .flatten()
    {
        for attempt in 0u64.. {
            let key = mix(seed ^ mix(attempt.wrapping_add(0x9E37_79B9_7F4A_7C15)));
            let drawn: u64 = counts
                .par_chunks_mut(PARENTS)
                .enumerate()
                .map(|(task, counts)| {
                    let mut rng =
                        Xoshiro256PlusPlus::seed_from_u64(key.wrapping_add(mix(task as u64 + 1)));
                    let mut sum = 0;
                    for count in counts {
                        let extra = poisson.sample::<Portable, _>(&mut rng) as u64;
                        *count = 1 + extra;
                        sum += extra;
                    }
                    sum
                })
                .sum();
            if drawn <= rest {
                left = rest - drawn;
                break;
            }
        }
    }
    let key = permute::uniform_key(seed);
    for i in 0..left {
        counts[permute::uniform(key, i, parents) as usize] += 1;
    }
    let mut out = Vec::with_capacity(counts.len() + 1);
    let mut at = 0;
    out.push(at);
    out.extend(counts.into_iter().map(|count| {
        at += count;
        at
    }));
    Ok(out)
}

/// The parent of each of rows `first..first + n` of a frame of `rows`, or
/// None for a row with no parent: whose ranks hold the row's.
pub fn parents(
    starts: &[u64],
    rows: u64,
    seed: u64,
    first: u64,
    n: u64,
) -> Result<Vec<Option<u32>>, String> {
    let held = starts.last().copied().unwrap_or(0);
    let end = first.checked_add(n).filter(|&end| end <= rows);
    if held > rows || end.is_none() || starts.len() > u32::MAX as usize {
        return Err(format!(
            "rows {first}..{first}+{n} of {rows} cannot take {held} children"
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let permutation = Permutation::new(rows as u128, seed);
    let mut out = vec![None; n as usize];
    out.par_chunks_mut(ROWS)
        .enumerate()
        .for_each(|(task, out)| {
            let mut at = first as u128 + (task * ROWS) as u128;
            // Small, as it is on the stack: a waiting task runs others above it.
            let mut ranks = [0u128; RUN];
            for run in out.chunks_mut(RUN) {
                let ranks = &mut ranks[..run.len()];
                permutation.apply_run(at, ranks);
                at += run.len() as u128;
                for (slot, &rank) in run.iter_mut().zip(ranks.iter()) {
                    let rank = rank as u64;
                    if rank < held {
                        *slot = Some(starts.partition_point(|&start| start <= rank) as u32 - 1);
                    }
                }
            }
        });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_parent_has_a_child_and_every_child_a_parent() {
        for (parents, children) in [(1, 1), (7, 7), (7, 8), (3, 5_000), (40_000, 90_000)] {
            let starts = starts(parents, children, 5).unwrap();
            assert_eq!(starts.len() as u64, parents + 1);
            assert_eq!(starts.last(), Some(&children));
            assert!(starts.windows(2).all(|w| w[0] < w[1]));
        }
        assert!(starts(8, 7, 5).is_err());
        assert!(starts(0, 7, 5).is_err());
    }

    /// The counts past the first are a multinomial draw's: over many
    /// parents, the mean the rest shared out, and the variance the mean's.
    #[test]
    fn the_rest_are_shared_out_evenly_at_random() {
        for mean in [2u64, 30] {
            let parents = 200_000u64;
            let starts = starts(parents, parents * (1 + mean), 11).unwrap();
            let extra = |w: &[u64]| (w[1] - w[0] - 1) as f64 - mean as f64;
            let variance =
                starts.windows(2).map(|w| extra(w).powi(2)).sum::<f64>() / parents as f64;
            assert!((variance / mean as f64 - 1.0).abs() < 0.03, "{variance}");
        }
    }

    #[test]
    fn a_window_is_the_whole_frames_there() {
        let starts = starts(300, 40_000, 5).unwrap();
        let whole = parents(&starts, 50_000, 9, 0, 50_000).unwrap();
        assert_eq!(whole.iter().filter(|p| p.is_none()).count(), 10_000);
        let mut counts = vec![0u64; 300];
        whole
            .iter()
            .flatten()
            .for_each(|&p| counts[p as usize] += 1);
        assert!(
            counts
                .iter()
                .zip(starts.windows(2))
                .all(|(&c, w)| c == w[1] - w[0])
        );
        for (first, n) in [(0, 10), (8_191, 3), (49_000, 1_000), (50_000, 0)] {
            let window = parents(&starts, 50_000, 9, first, n).unwrap();
            assert_eq!(window, whole[first as usize..(first + n) as usize]);
        }
        assert!(parents(&starts, 50_000, 9, 49_999, 2).is_err());
        assert!(parents(&starts, 39_999, 9, 0, 1).is_err());
    }
}
