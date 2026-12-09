//! Chunking with random sizes, overlap, and heading mode must not panic, and every chunk
//! must be an in-order slice of the input that respects `chunk_size` and loses no words.
#![no_main]

use libfuzzer_sys::fuzz_target;
use preembed_core::chunk;

fuzz_target!(|input: (u16, u16, bool, &str)| {
    let (size, overlap, preserve_headings, text) = input;
    let chunk_size = usize::from(size % 512) + 1;
    let overlap = usize::from(overlap) % chunk_size;

    let spans = chunk::chunk_spans(text, chunk_size, overlap, preserve_headings);
    let mut previous = (0, 0);
    let mut covered = 0;
    for &(start, end) in &spans {
        assert!(start < end && end <= text.len(), "bad span {start}..{end}");
        assert!(text.is_char_boundary(start) && text.is_char_boundary(end));
        assert!(previous <= (start, end), "spans out of order");
        let piece = &text[start..end];
        assert!(piece.split_whitespace().count() <= chunk_size);
        // Every non-whitespace byte between chunks must be covered by some chunk.
        if start > covered {
            assert!(text[covered..start].trim().is_empty(), "words dropped");
        }
        covered = covered.max(end);
        previous = (start, end);
    }
    assert!(text[covered..].trim().is_empty(), "trailing words dropped");

    let chunks = chunk::chunk_text(text, chunk_size, overlap, preserve_headings);
    assert_eq!(chunks.len(), spans.len());
});
