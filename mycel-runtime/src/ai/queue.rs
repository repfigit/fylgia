//! Priority queue for local GPU inference (`Ollama` / `llama-server`).
//!
//! Ensures interactive harness sessions preempt queued background/cron
//! requests while guaranteeing bounded concurrency, FIFO ordering within the
//! same priority, anti-starvation aging, and cancellation-safe RAII permits.

use std::cmp::Reverse;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

/// Default anti-starvation aging step duration.
const DEFAULT_AGING_THRESHOLD: Duration = Duration::from_secs(30);

/// Scheduling priority for local GPU inference requests.
///
/// Ordered so `Interactive > Normal > Background`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum InferencePriority {
    Background = 0,
    #[default]
    Normal = 1,
    Interactive = 2,
}

impl InferencePriority {
    fn as_u8(self) -> u8 {
        match self {
            InferencePriority::Background => 0,
            InferencePriority::Normal => 1,
            InferencePriority::Interactive => 2,
        }
    }
}

/// Point-in-time snapshot of local GPU queue utilization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QueueStats {
    pub in_flight: usize,
    pub queued_interactive: usize,
    pub queued_normal: usize,
    pub queued_background: usize,
    pub total_served: u64,
}

#[derive(Debug)]
struct WaiterEntry {
    id: u64,
    priority: InferencePriority,
    enqueued_at: Instant,
    notify: Arc<Notify>,
}

#[derive(Debug)]
struct QueueState {
    max_concurrent: usize,
    aging_threshold: Option<Duration>,
    in_flight: usize,
    total_served: u64,
    next_seq: u64,
    waiters: Vec<WaiterEntry>,
    granted_ids: HashSet<u64>,
}

impl QueueState {
    fn effective_priority(&self, entry: &WaiterEntry, now: Instant) -> u8 {
        let base = entry.priority.as_u8();
        let Some(step) = self.aging_threshold else {
            return base;
        };
        if step.is_zero() {
            return base;
        }
        let elapsed = now.saturating_duration_since(entry.enqueued_at);
        let boosts = (elapsed.as_nanos() / step.as_nanos()).min(2) as u8;
        base.saturating_add(boosts)
            .min(InferencePriority::Interactive.as_u8())
    }

    fn pop_next_waiter(&mut self, now: Instant) -> Option<WaiterEntry> {
        if self.waiters.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_key = (
            self.effective_priority(&self.waiters[0], now),
            Reverse(self.waiters[0].id),
        );
        for (idx, entry) in self.waiters.iter().enumerate().skip(1) {
            let key = (self.effective_priority(entry, now), Reverse(entry.id));
            if key > best_key {
                best_key = key;
                best_idx = idx;
            }
        }
        Some(self.waiters.swap_remove(best_idx))
    }

    /// Release one in-flight slot and immediately hand it off to the highest-priority
    /// waiting request (if any) without dropping `in_flight` to zero in between,
    /// preventing lower-priority callers from barging in.
    fn release_one(&mut self) {
        self.in_flight = self.in_flight.saturating_sub(1);
        let now = Instant::now();
        while self.in_flight < self.max_concurrent {
            let Some(next) = self.pop_next_waiter(now) else {
                break;
            };
            self.in_flight += 1;
            self.granted_ids.insert(next.id);
            next.notify.notify_one();
        }
    }
}

#[derive(Debug)]
struct QueueInner {
    state: Mutex<QueueState>,
}

impl QueueInner {
    fn lock_state(&self) -> std::sync::MutexGuard<'_, QueueState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn cancel_or_release_waiter(&self, id: u64) {
        let mut state = self.lock_state();
        if state.granted_ids.remove(&id) {
            state.release_one();
        } else {
            state.waiters.retain(|w| w.id != id);
        }
    }
}

/// Async priority queue governing access to the local GPU inference backend.
#[derive(Debug, Clone)]
pub struct LocalGpuQueue {
    inner: Arc<QueueInner>,
}

impl Default for LocalGpuQueue {
    fn default() -> Self {
        Self::new(1)
    }
}

impl LocalGpuQueue {
    /// Create a queue with `max_concurrent` slots (clamped to `>= 1`) and
    /// default anti-starvation aging.
    pub fn new(max_concurrent: usize) -> Self {
        Self::with_aging(max_concurrent, Some(DEFAULT_AGING_THRESHOLD))
    }

    /// Create a queue with an explicit anti-starvation aging threshold
    /// (`None` disables aging and enforces strict priority + FIFO).
    pub fn with_aging(max_concurrent: usize, aging_threshold: Option<Duration>) -> Self {
        Self {
            inner: Arc::new(QueueInner {
                state: Mutex::new(QueueState {
                    max_concurrent: max_concurrent.max(1),
                    aging_threshold,
                    in_flight: 0,
                    total_served: 0,
                    next_seq: 0,
                    waiters: Vec::new(),
                    granted_ids: HashSet::new(),
                }),
            }),
        }
    }

    /// Maximum concurrent local GPU inference slots.
    pub fn max_concurrent(&self) -> usize {
        self.inner.lock_state().max_concurrent
    }

    /// Acquire a local GPU execution permit, waiting in priority order if all
    /// slots are currently busy.
    pub async fn acquire(&self, priority: InferencePriority) -> LocalGpuPermit {
        let (id, notify) = {
            let mut state = self.inner.lock_state();
            if state.in_flight < state.max_concurrent && state.waiters.is_empty() {
                state.in_flight += 1;
                state.total_served += 1;
                return LocalGpuPermit {
                    inner: Arc::clone(&self.inner),
                    priority,
                };
            }

            let id = state.next_seq;
            state.next_seq = state.next_seq.wrapping_add(1);
            let notify = Arc::new(Notify::new());
            state.waiters.push(WaiterEntry {
                id,
                priority,
                enqueued_at: Instant::now(),
                notify: Arc::clone(&notify),
            });
            (id, notify)
        };

        struct WaiterGuard {
            inner: Arc<QueueInner>,
            id: u64,
            acquired: bool,
        }

        impl Drop for WaiterGuard {
            fn drop(&mut self) {
                if !self.acquired {
                    self.inner.cancel_or_release_waiter(self.id);
                }
            }
        }

        let mut guard = WaiterGuard {
            inner: Arc::clone(&self.inner),
            id,
            acquired: false,
        };

        loop {
            let notified = notify.notified();
            {
                let mut state = self.inner.lock_state();
                if state.granted_ids.remove(&id) {
                    state.total_served += 1;
                    guard.acquired = true;
                    return LocalGpuPermit {
                        inner: Arc::clone(&self.inner),
                        priority,
                    };
                }
            }
            notified.await;
        }
    }

    /// Attempt to acquire a permit without waiting.
    #[allow(dead_code)]
    pub fn try_acquire(&self, priority: InferencePriority) -> Option<LocalGpuPermit> {
        let mut state = self.inner.lock_state();
        if state.in_flight < state.max_concurrent && state.waiters.is_empty() {
            state.in_flight += 1;
            state.total_served += 1;
            Some(LocalGpuPermit {
                inner: Arc::clone(&self.inner),
                priority,
            })
        } else {
            None
        }
    }

    /// Snapshot current queue depth, in-flight count, and total served permits.
    pub fn stats(&self) -> QueueStats {
        let state = self.inner.lock_state();
        let mut queued_interactive = 0usize;
        let mut queued_normal = 0usize;
        let mut queued_background = 0usize;
        for w in &state.waiters {
            match w.priority {
                InferencePriority::Interactive => queued_interactive += 1,
                InferencePriority::Normal => queued_normal += 1,
                InferencePriority::Background => queued_background += 1,
            }
        }
        QueueStats {
            in_flight: state.in_flight,
            queued_interactive,
            queued_normal,
            queued_background,
            total_served: state.total_served,
        }
    }
}

/// RAII guard holding a local GPU inference slot. Releases the slot on drop.
#[derive(Debug)]
pub struct LocalGpuPermit {
    inner: Arc<QueueInner>,
    priority: InferencePriority,
}

impl LocalGpuPermit {
    /// Priority with which this permit was acquired.
    #[allow(dead_code)]
    pub fn priority(&self) -> InferencePriority {
        self.priority
    }
}

impl Drop for LocalGpuPermit {
    fn drop(&mut self) {
        let mut state = self.inner.lock_state();
        state.release_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;

    #[test]
    fn test_priority_ordering() {
        assert!(InferencePriority::Interactive > InferencePriority::Normal);
        assert!(InferencePriority::Normal > InferencePriority::Background);
        assert!(InferencePriority::Interactive > InferencePriority::Background);
    }

    #[tokio::test]
    async fn test_raii_permit_release_and_queue_stats() {
        let queue = LocalGpuQueue::default();
        assert_eq!(queue.max_concurrent(), 1);
        assert_eq!(
            queue.stats(),
            QueueStats {
                in_flight: 0,
                queued_interactive: 0,
                queued_normal: 0,
                queued_background: 0,
                total_served: 0,
            }
        );

        let permit = queue.acquire(InferencePriority::Normal).await;
        assert_eq!(permit.priority(), InferencePriority::Normal);
        assert!(queue.try_acquire(InferencePriority::Interactive).is_none());
        assert_eq!(
            queue.stats(),
            QueueStats {
                in_flight: 1,
                queued_interactive: 0,
                queued_normal: 0,
                queued_background: 0,
                total_served: 1,
            }
        );

        drop(permit);
        assert_eq!(
            queue.stats(),
            QueueStats {
                in_flight: 0,
                queued_interactive: 0,
                queued_normal: 0,
                queued_background: 0,
                total_served: 1,
            }
        );

        let permit2 = queue.try_acquire(InferencePriority::Background).unwrap();
        assert_eq!(queue.stats().in_flight, 1);
        assert_eq!(queue.stats().total_served, 2);
        drop(permit2);
        assert_eq!(queue.stats().in_flight, 0);
    }

    #[tokio::test]
    async fn test_interactive_preempts_background_and_normal_when_slot_frees() {
        let queue = LocalGpuQueue::new(1);
        let holder = queue.acquire(InferencePriority::Normal).await;

        let order = Arc::new(StdMutex::new(Vec::new()));

        let q_bg1 = queue.clone();
        let o_bg1 = Arc::clone(&order);
        let t_bg1 = tokio::spawn(async move {
            let _p = q_bg1.acquire(InferencePriority::Background).await;
            o_bg1.lock().unwrap().push("bg-1");
        });

        let q_norm = queue.clone();
        let o_norm = Arc::clone(&order);
        let t_norm = tokio::spawn(async move {
            let _p = q_norm.acquire(InferencePriority::Normal).await;
            o_norm.lock().unwrap().push("normal-1");
        });

        // Wait until both background and normal tasks are queued before enqueueing interactive.
        while queue.stats().queued_background < 1 || queue.stats().queued_normal < 1 {
            tokio::task::yield_now().await;
        }

        let q_int = queue.clone();
        let o_int = Arc::clone(&order);
        let t_int = tokio::spawn(async move {
            let _p = q_int.acquire(InferencePriority::Interactive).await;
            o_int.lock().unwrap().push("interactive-1");
        });

        while queue.stats().queued_interactive < 1 {
            tokio::task::yield_now().await;
        }

        let stats = queue.stats();
        assert_eq!(stats.in_flight, 1);
        assert_eq!(stats.queued_interactive, 1);
        assert_eq!(stats.queued_normal, 1);
        assert_eq!(stats.queued_background, 1);
        assert_eq!(stats.total_served, 1);

        // Release initial holder -> Interactive must go first, then Normal, then Background.
        drop(holder);
        t_int.await.unwrap();
        t_norm.await.unwrap();
        t_bg1.await.unwrap();

        assert_eq!(
            *order.lock().unwrap(),
            vec!["interactive-1", "normal-1", "bg-1"]
        );
        let final_stats = queue.stats();
        assert_eq!(final_stats.in_flight, 0);
        assert_eq!(final_stats.total_served, 4);
    }

    #[tokio::test]
    async fn test_fifo_within_same_priority() {
        let queue = LocalGpuQueue::new(1);
        let holder = queue.acquire(InferencePriority::Interactive).await;

        let order = Arc::new(StdMutex::new(Vec::new()));
        let mut handles = Vec::new();
        for idx in 0..4usize {
            let q = queue.clone();
            let o = Arc::clone(&order);
            handles.push(tokio::spawn(async move {
                let _p = q.acquire(InferencePriority::Normal).await;
                o.lock().unwrap().push(idx);
            }));
            while queue.stats().queued_normal <= idx {
                tokio::task::yield_now().await;
            }
        }

        drop(holder);
        for h in handles {
            h.await.unwrap();
        }
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2, 3]);
    }

    #[tokio::test]
    async fn test_anti_starvation_aging_promotes_old_background_request() {
        let queue = LocalGpuQueue::with_aging(1, Some(Duration::from_millis(20)));
        let holder = queue.acquire(InferencePriority::Interactive).await;

        let order = Arc::new(StdMutex::new(Vec::new()));
        let q_bg = queue.clone();
        let o_bg = Arc::clone(&order);
        let t_bg = tokio::spawn(async move {
            let _p = q_bg.acquire(InferencePriority::Background).await;
            o_bg.lock().unwrap().push("aged-bg");
        });
        while queue.stats().queued_background < 1 {
            tokio::task::yield_now().await;
        }

        // Let the background request age past 2 * aging_threshold (40ms) -> promoted to Interactive.
        tokio::time::sleep(Duration::from_millis(55)).await;

        let q_int = queue.clone();
        let o_int = Arc::clone(&order);
        let t_int = tokio::spawn(async move {
            let _p = q_int.acquire(InferencePriority::Interactive).await;
            o_int.lock().unwrap().push("fresh-interactive");
        });
        while queue.stats().queued_interactive < 1 {
            tokio::task::yield_now().await;
        }

        drop(holder);
        t_bg.await.unwrap();
        t_int.await.unwrap();

        assert_eq!(*order.lock().unwrap(), vec!["aged-bg", "fresh-interactive"]);
    }

    #[tokio::test]
    async fn test_cancelled_waiter_does_not_leak_slot() {
        let queue = LocalGpuQueue::new(1);
        let holder = queue.acquire(InferencePriority::Normal).await;

        let q_cancel = queue.clone();
        let cancelled = tokio::spawn(async move {
            let _ = tokio::time::timeout(
                Duration::from_millis(15),
                q_cancel.acquire(InferencePriority::Interactive),
            )
            .await;
        });

        cancelled.await.unwrap();
        assert_eq!(queue.stats().queued_interactive, 0);

        drop(holder);
        assert_eq!(queue.stats().in_flight, 0);
        // Slot must still be acquirable cleanly.
        let p = queue.try_acquire(InferencePriority::Normal).unwrap();
        assert_eq!(queue.stats().in_flight, 1);
        drop(p);
    }

    #[tokio::test]
    async fn test_multi_concurrency_queue() {
        let queue = LocalGpuQueue::new(2);
        let p1 = queue.acquire(InferencePriority::Normal).await;
        let p2 = queue.acquire(InferencePriority::Background).await;
        assert_eq!(queue.stats().in_flight, 2);
        assert!(queue.try_acquire(InferencePriority::Interactive).is_none());

        drop(p1);
        let p3 = queue.try_acquire(InferencePriority::Interactive).unwrap();
        assert_eq!(queue.stats().in_flight, 2);
        assert_eq!(queue.stats().total_served, 3);
        drop(p2);
        drop(p3);
        assert_eq!(queue.stats().in_flight, 0);
    }
}
