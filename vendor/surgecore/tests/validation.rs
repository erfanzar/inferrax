//! A rejected batch or runner output must be safe to retry.

use surgecore::engine::request::{NewRequest, Sampling, FLAG_VISION};
use surgecore::engine::sched::{commit::Output, Policy};
use surgecore::engine::{CoreError, EngineConfig, EngineCore};
use surgecore::kv::group::{Group, Kind};

fn engine() -> EngineCore {
    EngineCore::new(&EngineConfig {
        max_rows: 2,
        max_model_len: 16,
        num_pages: 3,
        dp_size: 1,
        groups: vec![Group {
            kind: Kind::Full,
            page_size: 16,
            type_index: 0,
        }],
        token_budget: 4,
        long_prefill_threshold: 0,
        chunked_prefill: true,
        token_safety_margin: None,
        policy: Policy::Fcfs,
        prefix_caching: false,
        snapshot_slots: 0,
        async_scheduling: false,
        req_buckets: vec![2],
        num_spec_tokens: 0,
        use_eagle: false,
        include_finished_set: false,
        dp_admission_hold: 0,
        decode_snapshots: false,
        snapshot_routing: false,
    })
    .unwrap()
}

fn request() -> NewRequest<'static> {
    NewRequest {
        prompt: &[1, 2],
        max_tokens: 4,
        min_tokens: 0,
        eos: None,
        ignore_eos: false,
        priority: 0,
        arrival: 0.0,
        flags: 0,
        stop_ids: &[],
        spans: &[],
        dp_rank: None,
        hash_extra: 0,
        sampling: Sampling::default(),
    }
}

#[test]
fn invalid_requests_reject_the_whole_batch() {
    let mut core = engine();
    let empty = core.counts();
    let image = NewRequest {
        prompt: &[1, 2, 3, 4, 5, 6],
        flags: FLAG_VISION,
        // Adjacent spans, ending exactly at the token budget and prompt boundaries.
        spans: &[(0, 4), (4, 6)],
        ..request()
    };
    let text = request();
    for invalid in [
        NewRequest {
            prompt: &[],
            ..text
        },
        NewRequest {
            prompt: &[1; 16],
            ..text
        },
        NewRequest {
            max_tokens: 0,
            ..text
        },
        NewRequest {
            dp_rank: Some(1),
            ..text
        },
        NewRequest {
            spans: &[(0, 2), (1, 3)],
            ..image
        }, // overlap
        NewRequest {
            spans: &[(2, 2)],
            ..image
        }, // empty
        NewRequest {
            spans: &[(4, 7)],
            ..image
        }, // past the prompt
        NewRequest {
            spans: &[(0, 5)],
            ..image
        }, // exceeds one step
    ] {
        assert!(
            matches!(core.add(&[text, invalid]), Err(CoreError::Value(_))),
            "{invalid:?}"
        );
        assert_eq!(core.counts(), empty);
        core.check().unwrap();
    }

    let handles = core.add(&[image]).unwrap();
    let plan = core.schedule().unwrap();
    assert_eq!(plan.handles, handles);
    assert_eq!(plan.scheduled, [4]);
    assert_eq!(plan.emits, [0]);
    core.commit(&plan, &Output::sampled(&[], &[0, 0])).unwrap();
    let next = core.schedule().unwrap();
    assert_eq!(next.scheduled, [2]);
    assert_eq!(next.emits, [1]);
    let events = core.commit(&next, &Output::sampled(&[7], &[0, 1])).unwrap();
    assert_eq!(events.handles, handles);
    assert_eq!(events.tokens, [7]);
}

#[test]
fn invalid_runner_output_leaves_the_same_plan_in_flight() {
    let mut core = engine();
    let handles = core.add(&[request(), request()]).unwrap();
    let plan = core.schedule().unwrap();
    assert_eq!(plan.handles, handles);
    let valid = Output::sampled(&[7, 8], &[0, 1, 2]);

    for invalid in [
        Output::sampled(&[7, 8], &[0, 2]),
        Output::sampled(&[7, 8], &[1, 1, 2]),
        Output::sampled(&[7, 8], &[0, 1, 1]),
        Output::sampled(&[7, 8], &[0, 3, 2]),
        Output {
            present: Some(&[1]),
            ..valid
        },
        Output {
            present: Some(&[1, 3]),
            ..valid
        },
        Output {
            accepted: Some(&[0]),
            ..valid
        },
        Output {
            drafts: Some((&[9], &[0, 0, 0])),
            ..valid
        },
    ] {
        assert!(
            matches!(core.commit(&plan, &invalid), Err(CoreError::Value(_))),
            "{invalid:?}"
        );
        assert_eq!(core.num_inflight(), 1);
    }

    let events = core.commit(&plan, &valid).unwrap();
    assert_eq!(events.handles, handles);
    assert_eq!(events.tokens, [7, 8]);
    assert_eq!(core.request(handles[0]).unwrap().tokens, [1, 2, 7]);
    assert_eq!(core.request(handles[1]).unwrap().tokens, [1, 2, 8]);
    assert_eq!(core.num_inflight(), 0);
    core.check().unwrap();
}

#[test]
fn listed_rows_without_samples_can_have_empty_ranges() {
    let output = Output {
        present: Some(&[0, 1, 2]),
        accepted: Some(&[-1, 0, -1]),
        drafts: Some((&[9, 10], &[0, 0, 2, 2])),
        ..Output::sampled(&[7], &[0, 0, 1, 1])
    };
    output.validate(3).unwrap();
    assert!(!output.is_listed(0));
    assert!(output.is_present(1));
    assert!(output.is_listed(2));
    assert!(!output.is_present(2));
    assert_eq!(output.sampled_of(1), [7]);
    assert_eq!(output.drafts_of(2), Some(&[][..]));
}
