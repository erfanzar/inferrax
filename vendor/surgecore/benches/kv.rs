//! CPU-only benchmarks for prefix hashing, the KV page pool and the waiting queues.
//!
//! They need no GPU and no model. Compare against a saved baseline on one idle machine:
//!
//! ```text
//! cargo bench -p surgecore --bench kv -- --save-baseline main
//! # switch to the branch under test
//! cargo bench -p surgecore --bench kv -- --baseline main
//! ```

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};
use surgecore::engine::sched::{Policy, Queue};
use surgecore::kv::hash::KeyHasher;
use surgecore::kv::pool::PagePool;

const PAGE_SIZE: usize = 256;
const POOL_PAGES: usize = 8_192;

/// Hashing every full page of a prompt: cost grows with context length.
fn prefix_chain(c: &mut Criterion) {
    let hasher = KeyHasher::new();
    let mut group = c.benchmark_group("prefix_chain");
    for len in [2_048usize, 32_768, 131_072] {
        let tokens: Vec<i32> = (0..len as i32).collect();
        group.throughput(Throughput::Elements(len as u64));
        group.bench_with_input(BenchmarkId::from_parameter(len), &tokens, |b, t| {
            b.iter(|| hasher.chain(black_box(t), PAGE_SIZE, 0))
        });
    }
    group.finish();
}

/// Taking free pages, from the front of the free list and from the last data-parallel shard.
/// The pool is returned from the routine so that dropping it is not timed.
fn get_new(c: &mut Criterion) {
    let mut group = c.benchmark_group("get_new");
    group.bench_function("front_64", |b| {
        b.iter_batched(
            || PagePool::new(POOL_PAGES, true).unwrap(),
            |mut pool| {
                let pages = pool.get_new(64, None).unwrap();
                (pool, pages)
            },
            BatchSize::SmallInput,
        )
    });
    // The free list is walked past three quarters of the pool before the shard's pages are found.
    let shard = ((POOL_PAGES * 3 / 4) as u32, POOL_PAGES as u32);
    group.bench_function("last_shard_64", |b| {
        b.iter_batched(
            || PagePool::new(POOL_PAGES, true).unwrap(),
            |mut pool| {
                let pages = pool.get_new(64, Some(shard)).unwrap();
                (pool, pages)
            },
            BatchSize::SmallInput,
        )
    });
    group.finish();
}

/// Dropping the references of a finished request, for several request sizes.
fn release(c: &mut Criterion) {
    let mut group = c.benchmark_group("release");
    for n in [16usize, 128, 1_024] {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter_batched(
                || {
                    let mut pool = PagePool::new(POOL_PAGES, true).unwrap();
                    let pages = pool.get_new(n, None).unwrap();
                    (pool, pages)
                },
                |(mut pool, pages)| {
                    pool.release(pages.iter().copied()).unwrap();
                    pool
                },
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

/// Cancelling a batch of waiting requests out of a long queue, for both policies.
fn queue_remove(c: &mut Criterion) {
    let mut group = c.benchmark_group("queue_remove");
    for (name, policy) in [("fcfs", Policy::Fcfs), ("priority", Policy::Priority)] {
        for waiting in [100u64, 1_000, 10_000] {
            let cancelled: Vec<u64> = (0..waiting).step_by(10).collect();
            group.throughput(Throughput::Elements(waiting));
            group.bench_with_input(BenchmarkId::new(name, waiting), &waiting, |b, &waiting| {
                b.iter_batched(
                    || {
                        let mut q = Queue::new(policy);
                        for h in 0..waiting {
                            q.push(h, ((h % 4) as i64, h as f64));
                        }
                        q
                    },
                    |mut q| {
                        q.remove(black_box(&cancelled));
                        q
                    },
                    BatchSize::SmallInput,
                )
            });
        }
    }
    group.finish();
}

criterion_group!(benches, prefix_chain, get_new, release, queue_remove);
criterion_main!(benches);
