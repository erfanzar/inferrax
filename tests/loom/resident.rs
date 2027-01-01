//! Run the production counter with Loom atomics, without building the Metal bridge.
use loom::sync::{Arc, atomic::AtomicUsize, mpsc};
use loom::thread;

#[path = "../../src/experts/resident.rs"]
mod resident;
use resident::ResidentBytes;

#[test]
fn owner_can_evict_as_soon_as_each_result_arrives() {
    loom::model(|| {
        let resident = Arc::new(ResidentBytes::default());
        let read = |bytes| {
            let (tx, rx) = mpsc::channel();
            let worker = resident.clone();
            let handle = thread::spawn(move || {
                worker.publish(bytes, Ok::<_, ()>(bytes), |result| tx.send(result).is_ok());
            });
            (rx, handle)
        };

        let (first, a) = read(3);
        let (second, b) = read(5);
        // The second result may already be charged before its receiver runs.
        let bytes = first.recv().unwrap().unwrap();
        assert!(matches!(resident.get(), 3 | 8));
        resident.remove(bytes);
        let bytes = second.recv().unwrap().unwrap();
        assert_eq!(resident.get(), 5);
        resident.remove(bytes);
        a.join().unwrap();
        b.join().unwrap();
        assert_eq!(resident.get(), 0);
    });
}

#[test]
fn undelivered_read_rolls_back_only_its_own_bytes() {
    loom::model(|| {
        let resident = Arc::new(ResidentBytes::default());
        resident.add(3);
        let worker = resident.clone();
        let handle = thread::spawn(move || {
            // Loom's mpsc does not model send failure on disconnect. Use a
            // closed, thread-local channel for this delivery attempt.
            let (tx, rx) = std::sync::mpsc::channel();
            drop(rx);
            worker.publish(5, Ok::<_, ()>(()), |result| {
                assert!(matches!(worker.get(), 5 | 8));
                tx.send(result).is_ok()
            });
        });
        resident.remove(3);
        assert!(matches!(resident.get(), 0 | 5));
        handle.join().unwrap();
        assert_eq!(resident.get(), 0);
    });
}

#[test]
fn failed_read_publishes_an_error_without_charging_bytes() {
    loom::model(|| {
        let resident = Arc::new(ResidentBytes::default());
        let worker = resident.clone();
        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            worker.publish(5, Err::<(), _>("read failed"), |result| {
                tx.send(result).is_ok()
            });
        });
        assert_eq!(rx.recv().unwrap(), Err("read failed"));
        assert_eq!(resident.get(), 0);
        handle.join().unwrap();
        assert_eq!(resident.get(), 0);
    });
}
