use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;

use crate::fasthash::{FnvBuildHasher, PassThroughHasher};

/// Dedupe result as input positions; callers look chunk text up in their input, so no chunk is
/// copied here.
#[derive(Debug, Clone, PartialEq)]
pub struct DedupeOutput {
    /// Input positions of retained chunks, ascending.
    pub retained_indices: Vec<usize>,
    /// One entry per removed chunk, in input order.
    pub duplicates: Vec<DuplicateMetadata>,
    /// One group per retained chunk with duplicates, in order of its first duplicate.
    pub duplicate_groups: Vec<DuplicateGroup>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DuplicateGroup {
    pub retained_index: usize,
    /// Positions in [`DedupeOutput::duplicates`].
    pub duplicates: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuplicateMetadata {
    /// Input position of the removed chunk.
    pub index: usize,
    pub retained_index: usize,
    pub kind: &'static str,
    pub similarity: f64,
}

#[derive(Debug, Clone)]
pub struct DedupeConfig {
    pub near_duplicate_threshold: f64,
    pub exact: bool,
    pub normalized: bool,
    pub near_duplicates: bool,
}

impl Default for DedupeConfig {
    fn default() -> Self {
        Self {
            near_duplicate_threshold: 0.9,
            exact: true,
            normalized: true,
            near_duplicates: true,
        }
    }
}

type ShingleMap<V> = HashMap<u64, V, BuildHasherDefault<PassThroughHasher>>;

#[derive(Debug, Default)]
struct LookupIndex<'a> {
    exact: HashMap<&'a str, usize>,
    normalized: HashMap<String, usize>,
}

#[derive(Debug, Clone)]
struct DuplicateMatch {
    retained_index: usize,
    kind: &'static str,
    similarity: f64,
}

/// Exact near-duplicate search using prefix filtering (Bayardo et al., "Scaling Up All Pairs
/// Similarity Search", 2007).
///
/// Shingles are ordered rarest-first by corpus frequency. Two sets whose Jaccard similarity
/// is at least `t` must share a shingle within their first `|s| - ceil(t * |s|) + 1`
/// shingles, so only those prefixes are indexed. Common shingles therefore never produce large candidate
/// lists, and every candidate is verified with the exact Jaccard similarity.
struct NearDuplicateIndex {
    threshold: f64,
    /// Shingle hashes per chunk, sorted ascending for merge-based intersection.
    shingles: Vec<Vec<u64>>,
    /// Shingle hashes per chunk, rarest first, truncated to the prefix length.
    prefixes: Vec<Vec<u64>>,
    postings: ShingleMap<Vec<u32>>,
    /// Per-record stamp of the last query that visited it, to skip repeat candidates.
    visited: Vec<u32>,
}

impl NearDuplicateIndex {
    /// Fails if there are more chunks than `u32` record ids (at most `capacity`).
    fn new(normalized: &[String], threshold: f64, capacity: usize) -> Result<Self, IndexFull> {
        if normalized.len() > capacity {
            return Err(IndexFull { limit: capacity });
        }
        let shingles: Vec<Vec<u64>> = normalized.iter().map(|text| shingle_set(text)).collect();
        let mut frequency: ShingleMap<u32> = ShingleMap::default();
        for set in &shingles {
            for &hash in set {
                *frequency.entry(hash).or_insert(0) += 1;
            }
        }

        let prefixes = shingles
            .iter()
            .map(|set| {
                let mut ranked: Vec<(u32, u64)> =
                    set.iter().map(|hash| (frequency[hash], *hash)).collect();
                let length = prefix_length(ranked.len(), threshold);
                if length < ranked.len() {
                    ranked.select_nth_unstable(length);
                    ranked.truncate(length);
                }
                ranked.into_iter().map(|(_, hash)| hash).collect()
            })
            .collect();

        Ok(Self {
            threshold,
            visited: vec![u32::MAX; shingles.len()],
            shingles,
            prefixes,
            postings: ShingleMap::default(),
        })
    }

    /// Best retained match for chunk `index` with similarity >= threshold.
    /// Ties resolve to the earliest retained chunk.
    fn find(&mut self, index: usize) -> Option<(usize, f64)> {
        let query = &self.shingles[index];
        if query.is_empty() {
            return None;
        }

        let mut best: Option<(usize, f64)> = None;
        // Below u32::MAX, checked in `new`.
        let stamp = index as u32;
        for hash in &self.prefixes[index] {
            let Some(records) = self.postings.get(hash) else {
                continue;
            };
            for &record in records {
                let record = record as usize;
                if self.visited[record] == stamp {
                    continue;
                }
                self.visited[record] = stamp;

                let candidate = &self.shingles[record];
                let (shorter, longer) = if query.len() < candidate.len() {
                    (query.len(), candidate.len())
                } else {
                    (candidate.len(), query.len())
                };
                // Length filter: Jaccard <= shorter / longer. The epsilon keeps it conservative.
                if (shorter as f64) < self.threshold * longer as f64 - 1e-9 {
                    continue;
                }

                let Some(similarity) = jaccard_at_least(query, candidate, self.threshold) else {
                    continue;
                };
                let better = match best {
                    None => true,
                    Some((best_record, best_similarity)) => {
                        similarity > best_similarity
                            || (similarity == best_similarity && record < best_record)
                    }
                };
                if better {
                    best = Some((record, similarity));
                }
            }
        }

        best
    }

    fn insert(&mut self, index: usize) {
        for &hash in &self.prefixes[index] {
            self.postings.entry(hash).or_default().push(index as u32);
        }
    }
}

/// Result of checking one chunk against a [`DedupeIndex`].
#[derive(Debug, Clone, PartialEq)]
pub struct IndexMatch {
    /// Retained-record id of the chunk it duplicates (ids count retained chunks from 0).
    pub retained_id: usize,
    pub kind: &'static str,
    pub similarity: f64,
}

/// Tag bit in `heads` and `links` distinguishing an inline singleton record id (bit 31 set)
/// from an index into `links` (bit 31 clear).
const INLINE_TAG: u32 = 1 << 31;
/// Maximum retained records and posting links in a [`DedupeIndex`] (31-bit tagged ids).
const MAX_TAGGED_CAPACITY: usize = INLINE_TAG as usize;
/// Maximum chunks for [`NearDuplicateIndex`] (`u32::MAX` is reserved as the unvisited stamp).
const MAX_BATCH_CAPACITY: usize = (u32::MAX - 1) as usize;

/// Retained shingles that must accumulate before the first re-ranking.
const DEFAULT_REBUILD_FLOOR: usize = 1 << 15;
/// Frequency sketch size bounds, in bits of slot index: 32 KB to 32 MB of packed 4-bit counters.
const MIN_SKETCH_BITS: u32 = 16;
const MAX_SKETCH_BITS: u32 = 26;

/// Returned when a dedupe index would exceed its maximum record or posting-link capacity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexFull {
    pub limit: usize,
}

impl std::fmt::Display for IndexFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "dedupe index is full: at most {} retained chunks and posting links",
            self.limit
        )
    }
}

impl std::error::Error for IndexFull {}

/// Dedupe state that persists across calls, for streaming corpora in batches.
///
/// Each chunk is checked against every chunk retained so far (exact, normalized, then near
/// duplicate, as in [`dedupe_chunks_with_config`]) and, if it is not a duplicate, retained.
///
/// `NearDuplicateIndex` orders shingles rarest-first by corpus frequency, which needs the
/// whole corpus up front. Here the corpus is not known, so the order is a frozen snapshot of
/// approximate shingle frequencies among retained chunks: saturating 4-bit counters (packed
/// two per byte, capping at 15) indexed by the top bits of the shingle hash (a shingle sharing
/// a slot with others counts as more frequent), ties broken by hash. Prefix filtering is exact
/// for any one total order shared by the indexed records and the query, so results match brute
/// force whatever the snapshot is; only speed depends on it. When the retained shingles have
/// doubled since the snapshot, the counters are rebuilt in one linear pass and every prefix is
/// re-indexed under them, which keeps total rebuild work linear in the retained content.
///
/// Memory is proportional to retained content: 8 bytes per distinct shingle of each retained
/// chunk; postings for the prefix shingles (singleton shingles are stored inline in `heads`
/// with bit 31 set, so only multi-record shingles allocate 8-byte entries in `links`); two
/// 16-byte keys per retained chunk; and the packed 4-bit counters (about two slots per
/// retained shingle, at most 32 MB). Exact and normalized lookups compare 128-bit hashes
/// instead of keeping the text.
pub struct DedupeIndex {
    config: DedupeConfig,
    exact: HashMap<u128, u32, FnvBuildHasher>,
    normalized: HashMap<u128, u32, FnvBuildHasher>,
    /// All retained shingle sets, back to back; `offsets[i]..offsets[i + 1]` is record `i`.
    shingles: Vec<u64>,
    offsets: Vec<usize>,
    /// Frozen 4-bit saturating frequency counters, packed two per byte; empty (every shingle
    /// ranks 0) until the first rebuild.
    frequency: Vec<u8>,
    /// `hash >> frequency_shift` is a shingle's counter slot.
    frequency_shift: u32,
    /// Posting lists: a singleton shingle stores `record | INLINE_TAG` directly in `heads`
    /// with no `links` entry. When a second record joins, `heads[shingle]` becomes an index
    /// into `links` (`(record, next)`), where `next` is either another link index or the
    /// initial `record | INLINE_TAG`.
    heads: ShingleMap<u32>,
    links: Vec<(u32, u32)>,
    /// Total prefix postings across all retained chunks (upper bound on `links.len()` across
    /// rebuilds).
    postings: usize,
    visited: Vec<u32>,
    query_stamp: u32,
    rebuild_floor: usize,
    next_rebuild: usize,
    /// Most records and postings the index may hold (at most [`MAX_TAGGED_CAPACITY`]); lowered
    /// in tests.
    capacity: usize,
    /// Upper bound on the sketch size in bits; lowered in tests to force collisions.
    max_sketch_bits: u32,
}

impl DedupeIndex {
    pub fn new(config: DedupeConfig) -> Self {
        Self::with_rebuild_floor(config, DEFAULT_REBUILD_FLOOR)
    }

    fn with_rebuild_floor(config: DedupeConfig, rebuild_floor: usize) -> Self {
        Self {
            config,
            exact: HashMap::default(),
            normalized: HashMap::default(),
            shingles: Vec::new(),
            offsets: vec![0],
            frequency: Vec::new(),
            frequency_shift: 64,
            heads: ShingleMap::default(),
            links: Vec::new(),
            postings: 0,
            visited: Vec::new(),
            query_stamp: 0,
            rebuild_floor,
            next_rebuild: rebuild_floor,
            capacity: MAX_TAGGED_CAPACITY,
            max_sketch_bits: MAX_SKETCH_BITS,
        }
    }

    /// Number of retained chunks.
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the duplicate match for `chunk`, or retains it and returns `None`.
    ///
    /// Fails, leaving the index unchanged, if retaining the chunk would exceed the index's
    /// 31-bit tagged record or posting-link capacity.
    pub fn check_and_add(&mut self, chunk: &str) -> Result<Option<IndexMatch>, IndexFull> {
        let config = &self.config;
        let normalized = if config.normalized || config.near_duplicates {
            normalize_for_dedupe(chunk)
        } else {
            String::new()
        };
        let exact_key = config.exact.then(|| hash128(chunk));
        let normalized_key =
            (config.normalized && !normalized.is_empty()).then(|| hash128(&normalized));

        if let Some(&id) = exact_key.and_then(|key| self.exact.get(&key)) {
            return Ok(Some(IndexMatch {
                retained_id: id as usize,
                kind: "exact",
                similarity: 1.0,
            }));
        }
        if let Some(&id) = normalized_key.and_then(|key| self.normalized.get(&key)) {
            return Ok(Some(IndexMatch {
                retained_id: id as usize,
                kind: "normalized",
                similarity: 1.0,
            }));
        }

        // Shingles are built only if the exact and normalized lookups miss.
        let query = if self.config.near_duplicates {
            shingle_set(&normalized)
        } else {
            Vec::new()
        };
        let prefix = self.prefix(&query);
        if let Some((id, similarity)) = self.find_near(&query, &prefix) {
            return Ok(Some(IndexMatch {
                retained_id: id,
                kind: "near_duplicate",
                similarity: round_similarity(similarity),
            }));
        }

        if self.len() >= self.capacity || self.postings + prefix.len() > self.capacity {
            return Err(IndexFull {
                limit: self.capacity,
            });
        }
        // Both record ids and link indices stay below INLINE_TAG (checked above).
        let id = self.len() as u32;
        if let Some(key) = exact_key {
            self.exact.entry(key).or_insert(id);
        }
        if let Some(key) = normalized_key {
            self.normalized.entry(key).or_insert(id);
        }
        self.postings += prefix.len();
        for hash in prefix {
            self.link(hash, id);
        }
        self.shingles.extend_from_slice(&query);
        self.offsets.push(self.shingles.len());
        self.visited.push(u32::MAX);
        if self.shingles.len() >= self.next_rebuild {
            self.rebuild();
        }
        Ok(None)
    }

    /// Callers keep `record < INLINE_TAG` and `links.len() < INLINE_TAG` (checked in `check_and_add`).
    fn link(&mut self, hash: u64, record: u32) {
        match self.heads.entry(hash) {
            Entry::Vacant(slot) => {
                slot.insert(record | INLINE_TAG);
            }
            Entry::Occupied(mut slot) => {
                let link_index = self.links.len() as u32;
                let prev = slot.insert(link_index);
                self.links.push((record, prev));
            }
        }
    }

    #[inline]
    fn increment_frequency(&mut self, hash: u64) {
        let slot = (hash >> self.frequency_shift) as usize;
        let shift = (slot & 1) * 4;
        let byte = &mut self.frequency[slot >> 1];
        if (*byte >> shift) & 0x0f < 0x0f {
            *byte += 1 << shift;
        }
    }

    #[inline]
    fn rank(&self, hash: u64) -> u8 {
        if self.frequency.is_empty() {
            0
        } else {
            let slot = (hash >> self.frequency_shift) as usize;
            (self.frequency[slot >> 1] >> ((slot & 1) * 4)) & 0x0f
        }
    }

    /// The `|s| - ceil(t * |s|) + 1` rarest shingles of `set` under the current snapshot.
    fn prefix(&self, set: &[u64]) -> Vec<u64> {
        let length = prefix_length(set.len(), self.config.near_duplicate_threshold);
        let mut ranked: Vec<(u8, u64)> = set.iter().map(|&hash| (self.rank(hash), hash)).collect();
        if length < ranked.len() {
            ranked.select_nth_unstable(length);
            ranked.truncate(length);
        }
        ranked.into_iter().map(|(_, hash)| hash).collect()
    }

    /// Recounts the frequency snapshot over the retained shingles and re-indexes every
    /// retained prefix under it.
    fn rebuild(&mut self) {
        // About two slots per shingle keeps collisions rare without a large table.
        let bits = (self.shingles.len().max(1) * 2)
            .next_power_of_two()
            .trailing_zeros()
            .clamp(
                MIN_SKETCH_BITS.min(self.max_sketch_bits),
                self.max_sketch_bits,
            );
        self.frequency_shift = 64 - bits;
        self.frequency.clear();
        let bytes = (1usize << bits).div_ceil(2);
        self.frequency.resize(bytes, 0);
        for index in 0..self.shingles.len() {
            let hash = self.shingles[index];
            self.increment_frequency(hash);
        }

        // Prefix lengths depend only on set sizes, so re-indexing creates at most `postings`
        // links: indices stay below INLINE_TAG.
        self.heads.clear();
        self.links.clear();
        for record in 0..self.len() {
            let set = &self.shingles[self.offsets[record]..self.offsets[record + 1]];
            for hash in self.prefix(set) {
                self.link(hash, record as u32);
            }
        }
        self.next_rebuild = (self.shingles.len() * 2).max(self.rebuild_floor);
    }

    /// Best retained record with similarity >= threshold; ties go to the earliest record.
    fn find_near(&mut self, query: &[u64], prefix: &[u64]) -> Option<(usize, f64)> {
        if query.is_empty() {
            return None;
        }
        let threshold = self.config.near_duplicate_threshold;
        self.query_stamp = self.query_stamp.wrapping_add(1);
        if self.query_stamp == u32::MAX {
            self.visited.fill(u32::MAX);
            self.query_stamp = 0;
        }

        let mut best: Option<(usize, f64)> = None;
        for hash in prefix {
            let Some(&head) = self.heads.get(hash) else {
                continue;
            };
            let mut cursor = head;
            loop {
                let (record, done) = if cursor & INLINE_TAG != 0 {
                    ((cursor & !INLINE_TAG) as usize, true)
                } else {
                    let (record, next) = self.links[cursor as usize];
                    cursor = next;
                    (record as usize, false)
                };

                if self.visited[record] != self.query_stamp {
                    self.visited[record] = self.query_stamp;

                    let candidate = &self.shingles[self.offsets[record]..self.offsets[record + 1]];
                    let (shorter, longer) = if query.len() < candidate.len() {
                        (query.len(), candidate.len())
                    } else {
                        (candidate.len(), query.len())
                    };
                    if (shorter as f64) >= threshold * longer as f64 - 1e-9 {
                        if let Some(similarity) = jaccard_at_least(query, candidate, threshold) {
                            let better = match best {
                                None => true,
                                Some((best_record, best_similarity)) => {
                                    similarity > best_similarity
                                        || (similarity == best_similarity && record < best_record)
                                }
                            };
                            if better {
                                best = Some((record, similarity));
                            }
                        }
                    }
                }

                if done {
                    break;
                }
            }
        }
        best
    }
}

/// 128-bit XXH3 key, one pass over the text. A collision would wrongly drop a chunk; among
/// `n` distinct keys its probability is about `n² / 2¹²⁹` (under 1e-20 for a billion keys).
/// Keys are compared only within one process, so the hash need not be seeded or DoS resistant.
pub(crate) fn hash128(text: &str) -> u128 {
    xxhash_rust::xxh3::xxh3_128(text.as_bytes())
}

fn prefix_length(set_size: usize, threshold: f64) -> usize {
    // Round the required overlap down (never up) so the prefix can only be longer than needed.
    let required = ((threshold * set_size as f64) - 1e-9).ceil().max(0.0) as usize;
    (set_size - required.min(set_size) + 1).min(set_size)
}

/// Jaccard similarity of two sorted shingle sets if it is at least `threshold`, else `None`.
///
/// `|L ∩ R| / |L ∪ R| >= t` needs `|L ∩ R| >= t (|L| + |R|) / (1 + t)`, so the merge stops
/// as soon as the shingles left cannot reach that overlap. On templated input most
/// candidates fail, usually long before either set is exhausted. The bound is lowered by
/// far more than float error (relative 1e-16) so it never rejects a pair whose computed
/// similarity reaches `threshold`; the result is the same as a full merge.
fn jaccard_at_least(left: &[u64], right: &[u64], threshold: f64) -> Option<f64> {
    jaccard_at_least_counting(left, right, threshold, &mut 0)
}

/// `jaccard_at_least`, also counting merge steps in `steps` so tests can check the early
/// exit without timing. The unused counter compiles away in `jaccard_at_least`.
#[inline(always)]
fn jaccard_at_least_counting(
    left: &[u64],
    right: &[u64],
    threshold: f64,
    steps: &mut usize,
) -> Option<f64> {
    let total = left.len() + right.len();
    let needed = threshold * total as f64 / (1.0 + threshold) - 1e-9 * total as f64 - 1e-9;
    let needed = needed.ceil().max(0.0) as usize;
    let (mut i, mut j, mut intersection) = (0, 0, 0usize);
    while i < left.len() && j < right.len() {
        *steps += 1;
        match left[i].cmp(&right[j]) {
            std::cmp::Ordering::Less => {
                i += 1;
                if intersection + (left.len() - i).min(right.len() - j) < needed {
                    return None;
                }
            }
            std::cmp::Ordering::Greater => {
                j += 1;
                if intersection + (left.len() - i).min(right.len() - j) < needed {
                    return None;
                }
            }
            std::cmp::Ordering::Equal => {
                intersection += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = total - intersection;
    let similarity = if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    };
    (similarity >= threshold).then_some(similarity)
}

/// Dedupes `chunks` in order. Fails if near-duplicate detection is on and there are more
/// chunks than its `u32` record ids allow (over four billion).
pub fn dedupe_chunks_with_config<S: AsRef<str>>(
    chunks: &[S],
    config: DedupeConfig,
) -> Result<DedupeOutput, IndexFull> {
    dedupe_chunks_with_capacity(chunks, config, MAX_BATCH_CAPACITY)
}

fn dedupe_chunks_with_capacity<S: AsRef<str>>(
    chunks: &[S],
    config: DedupeConfig,
    capacity: usize,
) -> Result<DedupeOutput, IndexFull> {
    let mut retained_indices = Vec::new();
    let mut duplicates: Vec<DuplicateMetadata> = Vec::new();
    let mut duplicate_groups: Vec<DuplicateGroup> = Vec::new();
    let mut group_index: HashMap<usize, usize> = HashMap::new(); // retained_index -> groups vec index
    let mut lookup = LookupIndex::default();

    // Normalization and shingling are skipped entirely when the modes that need them are off.
    let normalized: Vec<String> = if config.normalized || config.near_duplicates {
        chunks
            .iter()
            .map(|chunk| normalize_for_dedupe(chunk.as_ref()))
            .collect()
    } else {
        Vec::new()
    };
    let mut near_index = config
        .near_duplicates
        .then(|| NearDuplicateIndex::new(&normalized, config.near_duplicate_threshold, capacity))
        .transpose()?;

    for (index, chunk) in chunks.iter().enumerate() {
        let chunk = chunk.as_ref();
        let duplicate = find_exact_or_normalized(chunk, normalized.get(index), &lookup, &config)
            .or_else(|| {
                near_index
                    .as_mut()?
                    .find(index)
                    .map(|(retained_index, similarity)| DuplicateMatch {
                        retained_index,
                        kind: "near_duplicate",
                        similarity: round_similarity(similarity),
                    })
            });

        if let Some(duplicate) = duplicate {
            let group = *group_index
                .entry(duplicate.retained_index)
                .or_insert_with(|| {
                    duplicate_groups.push(DuplicateGroup {
                        retained_index: duplicate.retained_index,
                        duplicates: Vec::new(),
                    });
                    duplicate_groups.len() - 1
                });
            duplicate_groups[group].duplicates.push(duplicates.len());
            duplicates.push(DuplicateMetadata {
                index,
                retained_index: duplicate.retained_index,
                kind: duplicate.kind,
                similarity: duplicate.similarity,
            });
            continue;
        }

        if config.exact {
            lookup.exact.entry(chunk).or_insert(index);
        }
        if config.normalized && !normalized[index].is_empty() {
            lookup
                .normalized
                .entry(normalized[index].clone())
                .or_insert(index);
        }
        if let Some(near_index) = near_index.as_mut() {
            near_index.insert(index);
        }
        retained_indices.push(index);
    }

    Ok(DedupeOutput {
        retained_indices,
        duplicates,
        duplicate_groups,
    })
}

fn find_exact_or_normalized(
    chunk: &str,
    normalized: Option<&String>,
    lookup: &LookupIndex,
    config: &DedupeConfig,
) -> Option<DuplicateMatch> {
    if config.exact {
        if let Some(&retained_index) = lookup.exact.get(chunk) {
            return Some(DuplicateMatch {
                retained_index,
                kind: "exact",
                similarity: 1.0,
            });
        }
    }
    if config.normalized {
        if let Some(normalized) = normalized.filter(|text| !text.is_empty()) {
            if let Some(&retained_index) = lookup.normalized.get(normalized.as_str()) {
                return Some(DuplicateMatch {
                    retained_index,
                    kind: "normalized",
                    similarity: 1.0,
                });
            }
        }
    }
    None
}

pub fn normalize_for_dedupe(chunk: &str) -> String {
    if chunk.is_ascii() {
        return normalize_ascii(chunk);
    }

    let mut output = String::with_capacity(chunk.len());
    let mut previous_was_space = true;

    for character in chunk.chars().flat_map(char::to_lowercase) {
        if character.is_alphanumeric() || character == '_' {
            output.push(character);
            previous_was_space = false;
        } else if !previous_was_space {
            output.push(' ');
            previous_was_space = true;
        }
    }

    output.trim().to_string()
}

/// Byte-level equivalent of `normalize_for_dedupe` for ASCII input.
fn normalize_ascii(chunk: &str) -> String {
    // Lowercased byte for word characters, 0 for separators.
    const TABLE: [u8; 128] = {
        let mut table = [0u8; 128];
        let mut byte = 0;
        while byte < 128 {
            let b = byte as u8;
            if b.is_ascii_alphanumeric() || b == b'_' {
                table[byte] = b.to_ascii_lowercase();
            }
            byte += 1;
        }
        table
    };
    let mut output = vec![0u8; chunk.len()];
    let mut length = 0;
    let mut previous_was_space = true;

    // Branch-free: always write, advance unless this is a repeated separator. `length`
    // never exceeds the bytes read so far, so the write is in bounds.
    for &byte in chunk.as_bytes() {
        let mapped = TABLE[usize::from(byte & 0x7f)];
        let is_word = mapped != 0;
        output[length] = if is_word { mapped } else { b' ' };
        length += usize::from(is_word | !previous_was_space);
        previous_was_space = !is_word;
    }
    output.truncate(length);

    if output.last() == Some(&b' ') {
        output.pop();
    }
    // Only ASCII bytes were written.
    String::from_utf8(output).expect("ASCII output")
}

/// Sorted, de-duplicated 3-word shingle hashes; texts shorter than 3 words hash as a whole.
fn shingle_set(normalized: &str) -> Vec<u64> {
    if normalized.is_empty() {
        return Vec::new();
    }
    // Normalized text is words joined by single spaces: hash each word once (FNV-1a), then
    // mix each window of three word hashes (murmur3 finalizer).
    let mut words: Vec<u64> = Vec::with_capacity(normalized.len() / 4 + 1);
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in normalized.as_bytes() {
        if byte == b' ' {
            words.push(hash);
            hash = 0xcbf2_9ce4_8422_2325;
        } else {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    words.push(hash);
    let mut hashes: Vec<u64> = if words.len() < 3 {
        vec![hash_words(&[normalized])]
    } else {
        words
            .windows(3)
            .map(|w| {
                let mut h = w[0].wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ w[1];
                h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ w[2];
                h ^= h >> 33;
                h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
                h ^= h >> 33;
                h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
                h ^ (h >> 33)
            })
            .collect()
    };
    hashes.sort_unstable();
    hashes.dedup();
    hashes
}

/// Fast, deterministic 64-bit hash of a word sequence (FNV-1a with a word separator and a
/// murmur3 finalizer so pass-through hash maps get well-distributed buckets).
fn hash_words(words: &[&str]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for word in words {
        for &byte in word.as_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash = (hash ^ 0xff).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    hash ^ (hash >> 33)
}

fn round_similarity(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Full-merge Jaccard similarity.
    fn jaccard(left: &[u64], right: &[u64]) -> f64 {
        let intersection = left
            .iter()
            .filter(|h| right.binary_search(h).is_ok())
            .count();
        let union = left.len() + right.len() - intersection;
        if union == 0 {
            0.0
        } else {
            intersection as f64 / union as f64
        }
    }

    /// Brute-force reference: compares each chunk with every retained chunk.
    fn reference(chunks: &[String], config: &DedupeConfig) -> Vec<(usize, usize, String, f64)> {
        let normalized: Vec<String> = chunks.iter().map(|c| normalize_for_dedupe(c)).collect();
        let shingles: Vec<Vec<u64>> = normalized.iter().map(|n| shingle_set(n)).collect();
        let mut retained: Vec<usize> = Vec::new();
        let mut removed = Vec::new();

        for index in 0..chunks.len() {
            let exact = config
                .exact
                .then(|| retained.iter().find(|&&r| chunks[r] == chunks[index]))
                .flatten();
            let normal = (config.normalized && !normalized[index].is_empty())
                .then(|| {
                    retained
                        .iter()
                        .find(|&&r| normalized[r] == normalized[index])
                })
                .flatten();
            let found = if let Some(&r) = exact {
                Some((r, "exact".to_string(), 1.0))
            } else if let Some(&r) = normal {
                Some((r, "normalized".to_string(), 1.0))
            } else if config.near_duplicates && !shingles[index].is_empty() {
                let mut best: Option<(usize, f64)> = None;
                for &r in &retained {
                    let similarity = jaccard(&shingles[index], &shingles[r]);
                    // Only chunks sharing at least one shingle can match (also at threshold 0).
                    if similarity > 0.0
                        && similarity >= config.near_duplicate_threshold
                        && best.is_none_or(|(_, b)| similarity > b)
                    {
                        best = Some((r, similarity));
                    }
                }
                best.map(|(r, sim)| (r, "near_duplicate".to_string(), round_similarity(sim)))
            } else {
                None
            };

            match found {
                Some((r, kind, sim)) => removed.push((index, r, kind, sim)),
                None => retained.push(index),
            }
        }
        removed
    }

    fn summary(output: &DedupeOutput) -> Vec<(usize, usize, String, f64)> {
        output
            .duplicates
            .iter()
            .map(|m| (m.index, m.retained_index, m.kind.to_string(), m.similarity))
            .collect()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(300))]

        #[test]
        fn prefix_filtered_dedupe_matches_brute_force(
            docs in proptest::collection::vec(
                proptest::collection::vec(prop::sample::select(vec!["alpha", "Beta", "gamma", "delta", "eps", "zeta", "eta"]), 0..12),
                0..25,
            ),
            threshold in 0.0f64..=1.0,
            exact in any::<bool>(),
            normalized in any::<bool>(),
        ) {
            let chunks: Vec<String> = docs.iter().map(|words| words.join(" ")).collect();
            let config = DedupeConfig { near_duplicate_threshold: threshold, exact, normalized, near_duplicates: true };

            let output = dedupe_chunks_with_config(&chunks, config.clone()).unwrap();

            prop_assert_eq!(summary(&output), reference(&chunks, &config));
            let removed: Vec<usize> = output.duplicates.iter().map(|m| m.index).collect();
            let expected: Vec<usize> = (0..chunks.len()).filter(|i| !removed.contains(i)).collect();
            prop_assert_eq!(&output.retained_indices, &expected);
            // Groups partition the duplicates by retained chunk, in order of first duplicate.
            let mut grouped: Vec<usize> = Vec::new();
            for group in &output.duplicate_groups {
                for &position in &group.duplicates {
                    prop_assert_eq!(output.duplicates[position].retained_index, group.retained_index);
                    grouped.push(position);
                }
            }
            grouped.sort_unstable();
            prop_assert_eq!(grouped, (0..output.duplicates.len()).collect::<Vec<_>>());
        }

        #[test]
        fn ascii_normalization_matches_unicode_path(text in "[ -~\\t\\n]{0,200}") {
            let mut unicode = String::new();
            let mut previous_was_space = true;
            for character in text.chars().flat_map(char::to_lowercase) {
                if character.is_alphanumeric() || character == '_' {
                    unicode.push(character);
                    previous_was_space = false;
                } else if !previous_was_space {
                    unicode.push(' ');
                    previous_was_space = true;
                }
            }
            prop_assert_eq!(normalize_ascii(&text), unicode.trim());
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(300))]

        // A small floor forces frequent re-ranking; results must stay exact across snapshots.
        #[test]
        fn persistent_index_matches_brute_force(
            docs in proptest::collection::vec(
                proptest::collection::vec(prop::sample::select(vec!["alpha", "Beta", "gamma", "delta", "eps", "zeta", "eta"]), 0..12),
                0..25,
            ),
            threshold in 0.0f64..=1.0,
            exact in any::<bool>(),
            normalized in any::<bool>(),
            floor in 1usize..40,
        ) {
            let chunks: Vec<String> = docs.iter().map(|words| words.join(" ")).collect();
            let config = DedupeConfig { near_duplicate_threshold: threshold, exact, normalized, near_duplicates: true };

            let mut index = DedupeIndex::with_rebuild_floor(config.clone(), floor);
            let mut retained: Vec<usize> = Vec::new();
            let mut removed = Vec::new();
            for (position, chunk) in chunks.iter().enumerate() {
                match index.check_and_add(chunk).unwrap() {
                    Some(found) => removed.push((
                        position,
                        retained[found.retained_id],
                        found.kind.to_string(),
                        found.similarity,
                    )),
                    None => retained.push(position),
                }
            }

            prop_assert_eq!(removed, reference(&chunks, &config));
            prop_assert_eq!(index.len(), retained.len());
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(300))]

        // A tiny sketch (2 to 8 counters) makes most shingles share a counter, so ranks are
        // mostly collisions. Results must stay exact whatever the ranking.
        #[test]
        fn colliding_frequency_sketch_matches_brute_force(
            docs in proptest::collection::vec(
                proptest::collection::vec(prop::sample::select(vec!["alpha", "Beta", "gamma", "delta", "eps", "zeta", "eta"]), 0..12),
                0..40,
            ),
            threshold in 0.0f64..=1.0,
            floor in 1usize..40,
            bits in 1u32..4,
        ) {
            let chunks: Vec<String> = docs.iter().map(|words| words.join(" ")).collect();
            let config = DedupeConfig { near_duplicate_threshold: threshold, exact: true, normalized: true, near_duplicates: true };

            let mut index = DedupeIndex::with_rebuild_floor(config.clone(), floor);
            index.max_sketch_bits = bits;
            let mut retained: Vec<usize> = Vec::new();
            let mut removed = Vec::new();
            for (position, chunk) in chunks.iter().enumerate() {
                match index.check_and_add(chunk).unwrap() {
                    Some(found) => removed.push((
                        position,
                        retained[found.retained_id],
                        found.kind.to_string(),
                        found.similarity,
                    )),
                    None => retained.push(position),
                }
            }

            prop_assert_eq!(removed, reference(&chunks, &config));
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(300))]

        // Exact and normalized lookups compare 128-bit hashes; with case, punctuation and
        // spacing variants of few words, they must agree with comparing the text itself.
        #[test]
        fn hashed_keys_match_brute_force(
            docs in proptest::collection::vec(
                proptest::collection::vec(prop::sample::select(vec!["a", "A", "b", "é", "É", "a,", "b.", "  ", "\t"]), 0..6),
                0..40,
            ),
            exact in any::<bool>(),
            normalized in any::<bool>(),
            near_duplicates in any::<bool>(),
        ) {
            let chunks: Vec<String> = docs.iter().map(|words| words.join(" ")).collect();
            let config = DedupeConfig { near_duplicate_threshold: 0.9, exact, normalized, near_duplicates };

            let mut index = DedupeIndex::new(config.clone());
            let mut retained: Vec<usize> = Vec::new();
            let mut removed = Vec::new();
            for (position, chunk) in chunks.iter().enumerate() {
                match index.check_and_add(chunk).unwrap() {
                    Some(found) => removed.push((
                        position,
                        retained[found.retained_id],
                        found.kind.to_string(),
                        found.similarity,
                    )),
                    None => retained.push(position),
                }
            }

            prop_assert_eq!(&removed, &reference(&chunks, &config));
            prop_assert_eq!(summary(&dedupe_chunks_with_config(&chunks, config.clone()).unwrap()), removed);
        }
    }

    #[test]
    fn full_index_errors_without_changing_state() {
        let mut index = DedupeIndex::new(DedupeConfig::default());
        assert_eq!(index.capacity, MAX_TAGGED_CAPACITY);
        assert_eq!(
            IndexFull {
                limit: index.capacity
            }
            .to_string(),
            format!(
                "dedupe index is full: at most {} retained chunks and posting links",
                MAX_TAGGED_CAPACITY
            )
        );
        index.capacity = 2;
        assert_eq!(index.check_and_add("one two three four"), Ok(None));
        assert_eq!(index.check_and_add("five six seven eight"), Ok(None));

        assert_eq!(
            index.check_and_add("nine ten eleven twelve"),
            Err(IndexFull { limit: 2 })
        );
        assert_eq!(index.len(), 2);
        // Duplicates of retained chunks still resolve, and the rejected chunk was not kept.
        assert_eq!(
            index
                .check_and_add("one two three four")
                .map(|m| m.map(|m| m.retained_id)),
            Ok(Some(0))
        );
        assert_eq!(
            index.check_and_add("nine ten eleven twelve"),
            Err(IndexFull { limit: 2 })
        );
    }

    #[test]
    fn prefix_length_stays_within_set() {
        for size in 1..300 {
            for step in 0..=100 {
                let length = prefix_length(size, step as f64 / 100.0);
                assert!(
                    (1..=size).contains(&length),
                    "size={size} step={step} length={length}"
                );
            }
        }
    }

    #[test]
    fn ties_resolve_to_earliest_retained_chunk() {
        let chunks = vec![
            "a b c d e f g h i j".to_string(),
            "a b c d e f g h i k".to_string(),
            "a b c d e f g h i j".replace('j', "x"),
        ];
        let config = DedupeConfig {
            near_duplicate_threshold: 0.5,
            exact: false,
            normalized: false,
            near_duplicates: true,
        };

        let output = dedupe_chunks_with_config(&chunks, config).unwrap();

        assert!(output.duplicates.iter().all(|m| m.retained_index == 0));
    }

    /// Chunks of one 60-word template where each of `variants` positions takes one of two
    /// words: every pair shares most shingles, so all are candidates of each other.
    fn templated(choices: &[Vec<bool>]) -> Vec<String> {
        choices
            .iter()
            .map(|picks| {
                let mut words: Vec<String> = (0..60).map(|i| format!("w{i}")).collect();
                for (slot, &pick) in picks.iter().enumerate() {
                    words[slot * 7 + 3] = if pick { "yes" } else { "no" }.to_string();
                }
                words.join(" ")
            })
            .collect()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(200))]

        // Low selectivity: pairwise similarities spread around the threshold, so the early
        // exit in `jaccard_at_least` fires often and must never change a result.
        #[test]
        fn templated_chunks_match_brute_force(
            choices in proptest::collection::vec(proptest::collection::vec(any::<bool>(), 8), 0..40),
            threshold in 0.5f64..=1.0,
            floor in 1usize..400,
        ) {
            let chunks = templated(&choices);
            let config = DedupeConfig {
                near_duplicate_threshold: threshold,
                exact: false,
                normalized: false,
                near_duplicates: true,
            };
            let expected = reference(&chunks, &config);
            prop_assert_eq!(
                summary(&dedupe_chunks_with_config(&chunks, config.clone()).unwrap()),
                expected.clone()
            );

            let mut index = DedupeIndex::with_rebuild_floor(config, floor);
            let mut retained: Vec<usize> = Vec::new();
            let mut removed = Vec::new();
            for (position, chunk) in chunks.iter().enumerate() {
                match index.check_and_add(chunk).unwrap() {
                    Some(found) => removed.push((
                        position,
                        retained[found.retained_id],
                        found.kind.to_string(),
                        found.similarity,
                    )),
                    None => retained.push(position),
                }
            }
            prop_assert_eq!(removed, expected);
        }

        #[test]
        fn jaccard_at_least_matches_full_merge(
            left in proptest::collection::btree_set(0u64..60, 0..40),
            right in proptest::collection::btree_set(0u64..60, 0..40),
            threshold in 0.0f64..=1.0,
        ) {
            let left: Vec<u64> = left.into_iter().collect();
            let right: Vec<u64> = right.into_iter().collect();
            let full = jaccard(&left, &right);
            prop_assert_eq!(
                jaccard_at_least(&left, &right, threshold),
                (full >= threshold).then_some(full)
            );
        }
    }

    #[test]
    fn jaccard_at_least_is_exact_at_the_threshold() {
        // 9 shared of 11: exactly 9/11, which the bound must not reject.
        let left: Vec<u64> = (0..10).collect();
        let right: Vec<u64> = (1..11).collect();
        let threshold = 9.0 / 11.0;
        assert_eq!(jaccard_at_least(&left, &right, threshold), Some(threshold));
        assert_eq!(jaccard_at_least(&left, &right, threshold + 1e-12), None);
    }

    #[test]
    fn jaccard_at_least_stops_early_on_dissimilar_sets() {
        // Without the early exit both merges take one step per element; with it the
        // disjoint pair stops after about a tenth of those steps at threshold 0.9.
        let size = 200_000u64;
        let left: Vec<u64> = (0..size).map(|i| i * 2).collect();
        let disjoint: Vec<u64> = (0..size).map(|i| i * 2 + 1).collect();
        let (mut similar, mut dissimilar) = (0, 0);
        assert!(jaccard_at_least_counting(&left, &left, 0.9, &mut similar).is_some());
        assert!(jaccard_at_least_counting(&left, &disjoint, 0.9, &mut dissimilar).is_none());
        assert_eq!(similar, size as usize);
        assert!(dissimilar * 5 < similar, "{dissimilar} vs {similar} steps");
    }

    #[test]
    fn batch_dedupe_errors_past_record_ids() {
        let chunks = ["one two three", "four five six", "seven eight nine"];
        let config = DedupeConfig::default();
        assert_eq!(
            dedupe_chunks_with_capacity(&chunks, config.clone(), 2),
            Err(IndexFull { limit: 2 })
        );
        assert!(dedupe_chunks_with_capacity(&chunks, config.clone(), 3).is_ok());
        let exact_only = DedupeConfig {
            near_duplicates: false,
            ..config
        };
        assert!(dedupe_chunks_with_capacity(&chunks, exact_only, 2).is_ok());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(300))]

        // Singletons live inline in `heads` (tag bit set, no `links` entry); multi-record
        // posting lists use `k - 1` links and terminate at the inline first record.
        #[test]
        fn tagged_postings_match_reference(
            ops in proptest::collection::vec((0u64..16, 0u32..INLINE_TAG), 1..120),
        ) {
            let mut index = DedupeIndex::new(DedupeConfig::default());
            let mut expected: HashMap<u64, Vec<u32>> = HashMap::new();
            for &(hash, record) in &ops {
                index.link(hash, record);
                expected.entry(hash).or_default().push(record);
            }

            // Every distinct hash keeps one record inline, so links holds exactly total - distinct.
            prop_assert_eq!(index.heads.len(), expected.len());
            prop_assert_eq!(index.links.len(), ops.len() - expected.len());

            for (&hash, records) in &expected {
                let head = index.heads[&hash];
                if records.len() == 1 {
                    prop_assert_eq!(head, records[0] | INLINE_TAG);
                } else {
                    prop_assert_eq!(head & INLINE_TAG, 0);
                }

                // Walk the posting list and verify it yields all inserted records (LIFO order).
                let mut walked = Vec::new();
                let mut cursor = head;
                loop {
                    if cursor & INLINE_TAG != 0 {
                        walked.push(cursor & !INLINE_TAG);
                        break;
                    }
                    let (rec, next) = index.links[cursor as usize];
                    walked.push(rec);
                    cursor = next;
                }
                walked.reverse();
                prop_assert_eq!(walked, records.clone());
            }
        }

        // Packed 4-bit counters saturate at 15 without spilling into the adjacent nibble in
        // the same byte, and exactness holds even when every slot saturates.
        #[test]
        fn nibble_frequency_counters_saturate_at_15(
            bits in 1u32..5,
            counts in proptest::collection::vec(0usize..40, 1..32),
        ) {
            let slots = 1usize << bits;
            let shift = 64 - bits;
            let mut index = DedupeIndex::new(DedupeConfig::default());
            index.frequency_shift = shift;
            index.frequency.resize(slots.div_ceil(2), 0);

            let mut expected = vec![0usize; slots];
            for (slot, &n) in counts.iter().enumerate() {
                let slot = slot % slots;
                expected[slot] += n;
                let hash = (slot as u64) << shift;
                for _ in 0..n {
                    index.increment_frequency(hash);
                }
            }

            for (slot, &count) in expected.iter().enumerate() {
                let hash = (slot as u64) << shift;
                prop_assert_eq!(index.rank(hash), count.min(15) as u8);
            }
        }
    }

    #[test]
    fn postings_overflow_errors_without_changing_state() {
        // Threshold 0.0 puts every shingle in the prefix (4 shingles for 6 words).
        let config = DedupeConfig {
            near_duplicate_threshold: 0.0,
            ..DedupeConfig::default()
        };
        let mut index = DedupeIndex::new(config);
        index.capacity = 5;
        assert_eq!(index.check_and_add("a b c d e f"), Ok(None));
        assert_eq!(index.postings, 4);
        // Second chunk needs 4 more postings (8 > 5), even though len() == 1 < 5.
        assert_eq!(
            index.check_and_add("g h i j k l"),
            Err(IndexFull { limit: 5 })
        );
        assert_eq!(index.len(), 1);
        assert_eq!(index.postings, 4);
    }
}
