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

    let output = dedupe_chunks_with_config(&chunks, config.clone()).unwrap();
    assert_eq!(
        output.retained_indices.len() + output.duplicates.len(),
        chunks.len()
    );
    assert!(output
        .retained_indices
        .windows(2)
        .all(|pair| pair[0] < pair[1]));
    // Retained and removed positions together cover every input chunk exactly once.
    let mut seen = vec![false; chunks.len()];
    for &index in &output.retained_indices {
        assert!(!std::mem::replace(&mut seen[index], true));
    }
    for duplicate in &output.duplicates {
        assert!(!std::mem::replace(&mut seen[duplicate.index], true));
        assert!(duplicate.retained_index < duplicate.index);
        assert!(output
            .retained_indices
            .binary_search(&duplicate.retained_index)
            .is_ok());
        assert!((0.0..=1.0).contains(&duplicate.similarity));
    }
    assert!(seen.iter().all(|&s| s));
    let mut grouped = vec![false; output.duplicates.len()];
    for group in &output.duplicate_groups {
        for &position in &group.duplicates {
            assert_eq!(
                output.duplicates[position].retained_index,
                group.retained_index
            );
            assert!(!std::mem::replace(&mut grouped[position], true));
        }
    }
    assert!(grouped.iter().all(|&g| g));

    let mut index = DedupeIndex::new(config);
    let streamed: Vec<usize> = chunks
        .iter()
        .enumerate()
        .filter(|(_, chunk)| index.check_and_add(chunk).unwrap().is_none())
        .map(|(position, _)| position)
        .collect();
    assert_eq!(streamed, output.retained_indices);
});
