//! Batch and streaming dedupe on arbitrary chunks and configs must not panic, must account
//! for every input chunk, and must agree with each other.
#![no_main]

use libfuzzer_sys::fuzz_target;
use preembed_core::dedupe::{dedupe_chunks_with_config, DedupeConfig, DedupeIndex};

fuzz_target!(|input: (u8, u8, Vec<String>)| {
    let (flags, threshold, chunks) = input;
    let config = DedupeConfig {
        near_duplicate_threshold: f64::from(threshold) / 255.0,
        exact: flags & 1 != 0,
        normalized: flags & 2 != 0,
        near_duplicates: flags & 4 != 0,
    };

    let output = dedupe_chunks_with_config(&chunks, config.clone());
    assert_eq!(
        output.retained_chunks.len() + output.duplicate_count,
        chunks.len()
    );
    assert_eq!(output.retained_indices.len(), output.retained_chunks.len());
    assert!(output
        .retained_indices
        .windows(2)
        .all(|pair| pair[0] < pair[1]));
    for (&index, retained) in output.retained_indices.iter().zip(&output.retained_chunks) {
        assert_eq!(&chunks[index], retained);
    }
    for duplicate in &output.duplicate_metadata {
        assert!(duplicate.retained_index < duplicate.index);
        assert_eq!(chunks[duplicate.retained_index], duplicate.retained_chunk);
        assert!((0.0..=1.0).contains(&duplicate.similarity));
    }

    let mut index = DedupeIndex::new(config);
    let streamed: Vec<usize> = chunks
        .iter()
        .enumerate()
        .filter(|(_, chunk)| index.check_and_add(chunk).unwrap().is_none())
        .map(|(position, _)| position)
        .collect();
    assert_eq!(streamed, output.retained_indices);
});
