use super::AtomicUsize;
use std::sync::atomic::Ordering;

/// Completed payloads owned by the cache, including unread worker results.
#[derive(Default)]
pub(super) struct ResidentBytes(AtomicUsize);

impl ResidentBytes {
    pub(super) fn get(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }

    pub(super) fn add(&self, bytes: usize) {
        self.0.fetch_add(bytes, Ordering::Relaxed);
    }

    pub(super) fn remove(&self, bytes: usize) {
        let previous = self.0.fetch_sub(bytes, Ordering::Relaxed);
        debug_assert!(previous >= bytes, "resident byte count underflow");
    }

    pub(super) fn publish<T, E>(
        &self,
        bytes: usize,
        result: Result<T, E>,
        deliver: impl FnOnce(Result<T, E>) -> bool,
    ) {
        // The owner can evict a payload as soon as it receives it, before
        // send returns. Only a failed delivery leaves the charge with us.
        let charge = if result.is_ok() { bytes } else { 0 };
        self.add(charge);
        if !deliver(result) {
            self.remove(charge);
        }
    }
}
