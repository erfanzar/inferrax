//! Opt-in escape from sustained exact repetition in a DeepSeek reasoning prefix.
const MAX_PERIOD: usize = 2048;
const HISTORY: usize = 3 * MAX_PERIOD;

pub(super) struct Guard {
    close: u32,
    active: bool,
    tail: Vec<u32>,
}

impl Guard {
    pub(super) fn new(tags: Option<(u32, u32)>, prompt: &[u32]) -> Option<Self> {
        let (open, close) = tags?;
        (prompt.last() == Some(&open)).then(|| Self {
            close,
            active: true,
            tail: Vec::new(),
        })
    }

    pub(super) fn observe(&mut self, ids: &mut [u32], stops: &[i32]) {
        if !self.active || ids.is_empty() {
            return;
        }
        if ids
            .iter()
            .any(|&id| id == self.close || stops.contains(&(id as i32)))
        {
            self.active = false;
            return;
        }
        self.tail.extend_from_slice(ids);
        let n = self.tail.len();
        for period in 1..=MAX_PERIOD.min(n / 3) {
            let span = if period <= 32 {
                (period * 6).max(64)
            } else {
                (period * 3).max(192)
            };
            if n < span || self.tail[n - 1] != self.tail[n - 1 - period] {
                continue;
            }
            if self.tail[n - span..n - period] == self.tail[n - span + period..] {
                // Accepted MTP drafts are already in KV. Only the last token is unfed.
                ids[ids.len() - 1] = self.close;
                self.active = false;
                return;
            }
        }
        if n > HISTORY + 256 {
            self.tail.drain(..n - HISTORY);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn guard() -> Guard {
        Guard::new(Some((9000, 9001)), &[9000]).unwrap()
    }

    #[test]
    fn changes_only_unfed_token_then_leaves_answer_alone() {
        for period in [1, 3, 32, 33, 220, MAX_PERIOD] {
            let mut g = guard();
            for start in (0..=HISTORY).step_by(5) {
                let mut ids: Vec<_> = (start..start + 5).map(|x| (x % period) as u32).collect();
                let before = ids.clone();
                g.observe(&mut ids, &[]);
                assert_eq!(ids[..4], before[..4]);
                if !g.active {
                    assert_eq!(ids[4], 9001);
                    break;
                }
            }
            assert!(!g.active);
            let mut answer = [7; 128];
            g.observe(&mut answer, &[]);
            assert_eq!(answer, [7; 128]);
        }
    }

    #[test]
    fn disabled_for_missing_tags_closed_prompts_and_natural_stops() {
        assert!(Guard::new(None, &[9000]).is_none());
        assert!(Guard::new(Some((9000, 9001)), &[9000, 9001]).is_none());
        for end in [9001, 9002] {
            let mut g = guard();
            g.observe(&mut [], &[]);
            g.observe(&mut [1; 63], &[]);
            assert!(g.active);
            let mut ids = [end, 1, 1];
            g.observe(&mut ids, &[9002]);
            assert_eq!(ids, [end, 1, 1]);
            assert!(!g.active);
        }
    }

    #[test]
    fn varying_records_keep_bounded_history() {
        let mut g = guard();
        for i in 0..3000 {
            g.observe(&mut [1, 2, 3, 10000 + i], &[]);
            assert!(g.active && g.tail.len() <= HISTORY + 256);
        }
    }
}
