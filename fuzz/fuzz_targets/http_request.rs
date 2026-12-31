#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| inferrax::server::fuzz_api::http(data));
