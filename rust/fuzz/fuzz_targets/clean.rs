//! Cleaning arbitrary text/HTML/Markdown must not panic and must return normalized text.
#![no_main]

use libfuzzer_sys::fuzz_target;
use preembed_core::clean;

fuzz_target!(|text: &str| {
    let flat = clean::clean_text(text);
    assert_eq!(clean::normalize_whitespace(&flat), flat);

    let structured = clean::clean_text_structured(text);
    assert_eq!(clean::normalize_structure(&structured), structured);
});
