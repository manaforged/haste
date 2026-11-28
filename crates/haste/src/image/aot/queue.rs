use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use rustc_hash::FxHashMap as HashMap;

use crate::names::ItemRef;
use crate::sema::Context;
use crate::sema::reach::Reached;
use crate::sema::ty::Kind;

struct QueueState {
    buckets: VecDeque<Vec<usize>>,
    loose: Vec<usize>,
    warm: Vec<usize>,
    active: usize,
}

pub(in crate::image) fn bucket_by_item(
    work: &[usize],
    item_of: impl Fn(usize) -> ItemRef,
) -> Vec<Vec<usize>> {
    let mut pos_map: HashMap<ItemRef, usize> = HashMap::default();
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    for &index in work {
        let item = item_of(index);
        if let Some(&pos) = pos_map.get(&item) {
            buckets[pos].push(index);
        } else {
            pos_map.insert(item, buckets.len());
            buckets.push(vec![index]);
        }
    }
    buckets
}

pub(in crate::image) fn lpt_chunks(buckets: Vec<Vec<usize>>, max_bucket: usize) -> Vec<Vec<usize>> {
    let mut chunks: Vec<Vec<usize>> = buckets
        .into_iter()
        .flat_map(|b| {
            if b.len() <= max_bucket {
                vec![b]
            } else {
                b.chunks(max_bucket).map(|c| c.to_vec()).collect()
            }
        })
        .collect();
    chunks.sort_by_key(|b| std::cmp::Reverse(b.len()));
    chunks
}

pub(in crate::image) enum AotWork<'a> {
    Compile(Vec<usize>, TaskGuard<'a>),
    Warm(usize),
}

pub(in crate::image) struct AotQueue {
    claimed: Vec<AtomicBool>,
    warmed: Vec<AtomicBool>,
    items: Box<[ItemRef]>,
    state: Mutex<QueueState>,
    wake: Condvar,
}

pub(in crate::image) struct TaskGuard<'a>(&'a AotQueue);

impl Drop for TaskGuard<'_> {
    fn drop(&mut self) {
        self.0.finish_task();
    }
}

impl AotQueue {
    pub(in crate::image) fn new(
        claimed: Vec<AtomicBool>,
        items: Box<[ItemRef]>,
        initial_buckets: Vec<Vec<usize>>,
    ) -> Arc<Self> {
        let warmed = (0..claimed.len()).map(|_| AtomicBool::new(false)).collect();
        Arc::new(Self {
            claimed,
            warmed,
            items,
            state: Mutex::new(QueueState {
                buckets: initial_buckets.into(),
                loose: Vec::new(),
                warm: Vec::new(),
                active: 0,
            }),
            wake: Condvar::new(),
        })
    }

    pub(in crate::image) fn claim(&self, idx: usize) -> bool {
        idx < self.claimed.len() && !self.claimed[idx].swap(true, Ordering::AcqRel)
    }

    pub(in crate::image) fn claim_warm(&self, idx: usize) -> bool {
        idx < self.warmed.len() && !self.warmed[idx].swap(true, Ordering::AcqRel)
    }

    pub(in crate::image) fn want_warm(&self) -> bool {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.buckets.is_empty() && s.warm.len() < 64
    }

    pub(in crate::image) fn push_warm(&self, items: Vec<usize>) {
        if !items.is_empty() {
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .warm
                .extend(items);
            self.wake.notify_all();
        }
    }

    pub(in crate::image) fn push_loose(&self, items: Vec<usize>) {
        if items.is_empty() {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.loose.extend(items);
        self.wake.notify_all();
    }

    pub(in crate::image) fn reseed_buckets(&self, buckets: Vec<Vec<usize>>) {
        if buckets.is_empty() {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.buckets.extend(buckets);
        self.wake.notify_all();
    }

    pub(in crate::image) fn pop(&self) -> Option<AotWork<'_>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(bucket) = state.buckets.pop_front() {
                state.active += 1;
                return Some(AotWork::Compile(bucket, TaskGuard(self)));
            }
            if state.active == 0 {
                if !state.loose.is_empty() {
                    let mut loose = std::mem::take(&mut state.loose);
                    loose.sort_unstable();
                    loose.dedup();
                    let mut buckets = bucket_by_item(&loose, |idx| self.items[idx]);
                    buckets.sort_by_key(|b| std::cmp::Reverse(b.len()));
                    state.buckets.extend(buckets);
                    if state.buckets.len() > 1 {
                        self.wake.notify_all();
                    }
                    continue;
                }
                self.wake.notify_all();
                return None;
            }
            if let Some(idx) = state.warm.pop() {
                return Some(AotWork::Warm(idx));
            }
            state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(in crate::image) fn take_all_pending(&self) -> Vec<usize> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while let Some(bucket) = state.buckets.pop_front() {
            out.extend(bucket);
        }
        out.append(&mut state.loose);
        out
    }

    fn finish_task(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active = state.active.saturating_sub(1);
        if state.active == 0 && state.buckets.is_empty() {
            self.wake.notify_all();
        }
    }
}

fn warmable_callee(cx: &Context<'_>, reached: &Reached, idx: usize) -> bool {
    let Some(((item, _), Ok(typed))) = reached.list.get(idx) else {
        return false;
    };
    if typed.is_reach_memo() {
        return false;
    }
    !cx.foreign(*item)
        && !cx.has_attr(*item, "cold")
        && cx.inline_attr(*item) != Some("never")
        && !typed
            .ret
            .is_some_and(|ret| matches!(cx.types.kind(ret), Kind::Never))
}

pub(in crate::image) fn collect_warm_callees(
    cx: &Context<'_>,
    reached: &Reached,
    queue: &AotQueue,
    seeds: &[usize],
) -> Vec<usize> {
    let mut frontier: VecDeque<(usize, u8)> = seeds.iter().map(|&s| (s, 0)).collect();
    let mut out = Vec::new();
    while let Some((u, depth)) = frontier.pop_front() {
        if depth >= 12 || out.len() >= 1024 {
            break;
        }
        for &callee in reached.direct_calls(u).into_iter().flatten() {
            if warmable_callee(cx, reached, callee) && queue.claim_warm(callee) {
                out.push(callee);
                if out.len() >= 1024 {
                    break;
                }
                frontier.push_back((callee, depth + 1));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(id: u32) -> ItemRef {
        ItemRef {
            krate: 0,
            file: 0,
            item: id,
        }
    }

    #[test]
    fn wave_barrier_drains_loose_deterministically() {
        let items: Box<[ItemRef]> = vec![item(0), item(1), item(1), item(2), item(1)].into();
        let make = |pushes: &[&[usize]]| {
            let claimed = (0..items.len()).map(|_| AtomicBool::new(false)).collect();
            let q = AotQueue::new(claimed, items.clone(), vec![vec![0]]);
            let Some(AotWork::Compile(first, guard)) = q.pop() else {
                panic!("expected initial bucket");
            };
            assert_eq!(first, vec![0]);
            for &batch in pushes {
                q.push_loose(batch.to_vec());
            }
            drop(guard);
            let mut waves = Vec::new();
            while let Some(AotWork::Compile(b, _g)) = q.pop() {
                waves.push(b);
            }
            waves
        };
        let a = make(&[&[4, 2], &[3, 1]]);
        let b = make(&[&[3], &[1, 4, 2]]);
        assert_eq!(a, b);
        assert_eq!(a, vec![vec![1, 2, 4], vec![3]]);
    }
}
