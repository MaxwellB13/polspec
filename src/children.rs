//! A foreign key whose rows are shared out: which rows are whose.
//!
//! How many children each parent has is settled first: one each where every
//! parent must have one, and the rest shared out at random, evenly or by a
//! skew -- the counts of a multinomial draw, exact, from memory in
//! proportion to the parents and not the rows (`starts`). The children of
//! parent `p` are then the ranks `starts[p]..starts[p + 1]`, and a row's
//! rank is its place in a keyed permutation of the frame's rows. So a row's
//! parent depends on its position alone, any window of rows is the whole
//! frame's there, and a parent knows how many children it has without a row
//! being drawn. Ranks past the last parent's are the rows with no parent.

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;

use crate::alias::Alias;
use crate::permute::{self, Permutation, mix};
use crate::samplers::{Math, Poisson, Portable};

/// Parents counted per task, each task from its own generator.
const PARENTS: usize = 16_384;

/// Rows placed per task.
const ROWS: usize = 8_192;

/// Rows ranked together.
const RUN: usize = 256;

/// What parents are weighted by, in a skewed key: the parent of rank `k`,
/// from 1, by `k^-skew`, the ranks a keyed permutation of the parents.
fn weights(parents: u64, seed: u64, skew: f64) -> Vec<f64> {
    let ranks = Permutation::new(parents as u128, mix(seed ^ 0x5851_F42D_4C95_7F2D));
    (0..parents as usize)
        .into_par_iter()
        .with_min_len(PARENTS)
        .map(|p| Portable::pow(ranks.apply(p as u128) as f64 + 1.0, -skew))
        .collect()
}

/// Where each parent's children start among `children` ranks, and, last,
/// where they end: `each` parent one, and the rest a draw each, uniform or
/// by `skew` (`weights`).
///
/// Independent Poisson counts are, given their sum, a multinomial draw of
/// that sum. So most of the rest is drawn as Poissons whose means are held,
/// together, five deviations short of it, and what they leave is drawn one
/// at a time. The one time in millions they overshoot, they are drawn again.
pub fn starts(
    parents: u64,
    children: u64,
    seed: u64,
    each: bool,
    skew: f64,
) -> Result<Vec<u64>, String> {
    let first = each as u64;
    let Some(rest) = children
        .checked_sub(parents * first)
        .filter(|_| parents > 0 && parents < u32::MAX as u64)
    else {
        return Err(format!(
            "{children} children cannot give each of {parents} parents one"
        ));
    };
    if !(skew.is_finite() && skew >= 0.0) {
        return Err(format!("a skew must be a number from 0 up, not {skew}"));
    }
    let weights = (skew > 0.0).then(|| weights(parents, seed, skew));
    // A plain left-to-right sum: the same bits on every platform.
    let total = weights
        .as_ref()
        .map_or(parents as f64, |w| w.iter().fold(0.0, |sum, w| sum + w));
    let mean = (rest as f64 - 5.0 * (rest as f64).sqrt()) / total;
    let mut counts = vec![first; parents as usize];
    let mut left = rest;
    if mean > 0.0 {
        let poisson = |mean| Poisson::new::<Portable>(mean).ok_or("too many children");
        let even = poisson(mean)?;
        for attempt in 0u64.. {
            let key = mix(seed ^ mix(attempt.wrapping_add(0x9E37_79B9_7F4A_7C15)));
            let drawn: u64 = counts
                .par_chunks_mut(PARENTS)
                .enumerate()
                .map(|(task, counts)| {
                    let mut rng =
                        Xoshiro256PlusPlus::seed_from_u64(key.wrapping_add(mix(task as u64 + 1)));
                    let mut sum = 0;
                    for (i, count) in counts.iter_mut().enumerate() {
                        let extra = match &weights {
                            None => even.sample::<Portable, _>(&mut rng),
                            // No weight is over 1, so none has a mean `even` could not.
                            Some(w) => Poisson::new::<Portable>(mean * w[task * PARENTS + i])
                                .map_or(0.0, |own| own.sample::<Portable, _>(&mut rng)),
                        } as u64;
                        *count = first + extra;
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
    match &weights {
        None => (0..left).for_each(|i| counts[permute::uniform(key, i, parents) as usize] += 1),
        Some(w) => {
            let table = Alias::new(w)?;
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(key);
            (0..left).for_each(|_| counts[table.sample(&mut rng) as usize] += 1);
        }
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
            let starts = starts(parents, children, 5, true, 0.0).unwrap();
            assert_eq!(starts.len() as u64, parents + 1);
            assert_eq!(starts.last(), Some(&children));
            assert!(starts.windows(2).all(|w| w[0] < w[1]));
        }
        assert!(starts(8, 7, 5, true, 0.0).is_err());
        assert!(starts(0, 7, 5, true, 0.0).is_err());
    }

    /// The counts past the first are a multinomial draw's: over many
    /// parents, the mean the rest shared out, and the variance the mean's.
    #[test]
    fn the_rest_are_shared_out_evenly_at_random() {
        for mean in [2u64, 30] {
            let parents = 200_000u64;
            let starts = starts(parents, parents * (1 + mean), 11, true, 0.0).unwrap();
            let extra = |w: &[u64]| (w[1] - w[0] - 1) as f64 - mean as f64;
            let variance =
                starts.windows(2).map(|w| extra(w).powi(2)).sum::<f64>() / parents as f64;
            assert!((variance / mean as f64 - 1.0).abs() < 0.03, "{variance}");
        }
    }

    /// Each parent's children are its weight's share of them, within the noise
    /// of a draw: the hottest parents one by one, and the rest together.
    #[test]
    fn a_skew_shares_the_children_out_by_rank() {
        let (parents, children) = (5_000u64, 1_000_000u64);
        for (skew, each) in [(0.5, false), (1.0, false), (1.0, true), (2.5, false)] {
            let starts = starts(parents, children, 11, each, skew).unwrap();
            assert_eq!(starts.last(), Some(&children));
            let mut counts: Vec<u64> = starts.windows(2).map(|w| w[1] - w[0]).collect();
            counts.sort_unstable_by(|a, b| b.cmp(a));
            let first = each as u64;
            assert!(counts[parents as usize - 1] >= first);
            let total: f64 = (1..=parents).map(|k| (k as f64).powf(-skew)).sum();
            let rest = (children - parents * first) as f64;
            for k in [1usize, 2] {
                let want = rest * (k as f64).powf(-skew) / total;
                let got = (counts[k - 1] - first) as f64;
                assert!(
                    (got - want).abs() < 5.0 * want.sqrt(),
                    "{skew}: {got} {want}"
                );
            }
        }
        assert!(super::starts(5, 5, 1, false, f64::NAN).is_err());
        assert!(super::starts(5, 5, 1, false, -1.0).is_err());
        // No rows, fewer than parents, and a skew that leaves all but one none.
        assert_eq!(super::starts(3, 0, 1, false, 1.0).unwrap(), [0, 0, 0, 0]);
        assert_eq!(super::starts(9, 4, 1, false, 1.0).unwrap()[9], 4);
        let one = super::starts(9, 400, 1, false, 900.0).unwrap();
        assert!(one.windows(2).any(|w| w[1] - w[0] == 400));
    }

    /// A parent with no children holds no rank, wherever it falls.
    #[test]
    fn a_childless_parent_is_given_no_row() {
        let starts = [0, 0, 2, 2, 2, 5, 5];
        let mut counts = [0; 6];
        for p in parents(&starts, 5, 3, 0, 5).unwrap() {
            counts[p.unwrap() as usize] += 1;
        }
        assert_eq!(counts, [0, 2, 0, 0, 3, 0]);
    }

    #[test]
    fn a_window_is_the_whole_frames_there() {
        let starts = starts(300, 40_000, 5, true, 0.0).unwrap();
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
