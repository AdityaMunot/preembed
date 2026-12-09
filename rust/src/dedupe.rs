use std::collections::HashMap;
use std::hash::{BuildHasherDefault, DefaultHasher, Hasher};

use crate::fasthash::FnvBuildHasher;

#[derive(Debug, Clone)]
pub struct DedupeOutput {
    pub retained_chunks: Vec<String>,
    /// Input positions of `retained_chunks`.
    pub retained_indices: Vec<usize>,
    pub removed_chunks: Vec<String>,
    pub duplicate_count: usize,
    pub duplicate_ratio: f64,
    pub duplicate_groups: Vec<DuplicateGroup>,
    pub duplicate_metadata: Vec<DuplicateMetadata>,
}

#[derive(Debug, Clone)]
pub struct DuplicateGroup {
    pub retained_index: usize,
    pub retained_chunk: String,
    pub duplicates: Vec<DuplicateMetadata>,
}

#[derive(Debug, Clone)]
pub struct DuplicateMetadata {
    pub index: usize,
    pub chunk: String,
    pub retained_index: usize,
    pub retained_chunk: String,
    pub kind: String,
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

/// Hasher for keys that are already well-mixed 64-bit hashes.
#[derive(Default)]
struct PassThroughHasher(u64);

impl Hasher for PassThroughHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 << 8) | u64::from(byte);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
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
    fn new(normalized: &[String], threshold: f64) -> Self {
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

        Self {
            threshold,
            visited: vec![u32::MAX; shingles.len()],
            shingles,
            prefixes,
            postings: ShingleMap::default(),
        }
    }

    /// Best retained match for chunk `index` with similarity >= threshold.
    /// Ties resolve to the earliest retained chunk.
    fn find(&mut self, index: usize) -> Option<(usize, f64)> {
        let query = &self.shingles[index];
        if query.is_empty() {
            return None;
        }

        let mut best: Option<(usize, f64)> = None;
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

                let similarity = jaccard(query, candidate);
                if similarity < self.threshold {
                    continue;
                }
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

/// Retained shingles that must accumulate before the first re-ranking.
/// End of a posting list.
const NO_LINK: u32 = u32::MAX;

const DEFAULT_REBUILD_FLOOR: usize = 1 << 15;
/// Largest batch, in estimated shingles, that gets an up-front snapshot: about 256 MB of
/// shingle hashes, or a corpus of roughly 190 MB.
const SNAPSHOT_BATCH_CAP: usize = 1 << 25;

/// Dedupe state that persists across calls, for streaming corpora in batches.
///
/// Each chunk is checked against every chunk retained so far (exact, normalized, then near
/// duplicate, as in [`dedupe_chunks_with_config`]) and, if it is not a duplicate, retained.
///
/// `NearDuplicateIndex` orders shingles rarest-first by corpus frequency, which needs the
/// whole corpus up front. Here the corpus is not known, so the order is a frozen snapshot of
/// the shingle frequencies among retained chunks, ties broken by hash. Prefix filtering is
/// exact for any one total order shared by the indexed records and the query, so results
/// match brute force whatever the snapshot is; only speed depends on it. When the retained
/// shingles have doubled since the snapshot, a new one is taken and every prefix is
/// re-indexed under it, which keeps total rebuild work linear in the retained content.
/// Shingles first seen after a snapshot count as frequency 0, i.e. rarest.
///
/// Memory is proportional to retained content: 8 bytes per distinct shingle of each retained
/// chunk, postings for the prefix shingles (about a tenth of them at the default threshold),
/// a snapshot entry per shingle that repeats, and two 16-byte keys per retained chunk. Exact and normalized lookups compare 128-bit hashes
/// instead of keeping the text.
pub struct DedupeIndex {
    config: DedupeConfig,
    exact: HashMap<u128, u32, FnvBuildHasher>,
    normalized: HashMap<u128, u32, FnvBuildHasher>,
    /// All retained shingle sets, back to back; `offsets[i]..offsets[i + 1]` is record `i`.
    shingles: Vec<u64>,
    offsets: Vec<usize>,
    /// Snapshot frequencies of the shingles that occur in more than one retained chunk.
    frequency: ShingleMap<u32>,
    /// Posting lists as linked lists: `heads[shingle]` indexes `links`, whose entries are
    /// `(record, next link)`. Far smaller than a `Vec` per shingle, since most are singletons.
    heads: ShingleMap<u32>,
    links: Vec<(u32, u32)>,
    visited: Vec<u32>,
    query_stamp: u32,
    rebuild_floor: usize,
    batch_cap: usize,
    next_rebuild: usize,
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
            frequency: ShingleMap::default(),
            heads: ShingleMap::default(),
            links: Vec::new(),
            visited: Vec::new(),
            query_stamp: 0,
            rebuild_floor,
            batch_cap: SNAPSHOT_BATCH_CAP,
            next_rebuild: rebuild_floor,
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
    pub fn check_and_add(&mut self, chunk: &str) -> Option<IndexMatch> {
        let normalized = self.normalize(chunk);
        let normalized_key = self.normalized_key(&normalized);
        let near = self.config.near_duplicates;
        // Shingles are built only if the exact and normalized lookups miss.
        self.check_and_add_prepared(chunk, normalized_key, || {
            if near {
                shingle_set(&normalized)
            } else {
                Vec::new()
            }
        })
    }

    /// [`check_and_add`](Self::check_and_add) for each chunk in order.
    ///
    /// For a whole input (`Pipeline.run`): when the index is empty and the batch is small enough to prepare at once (about
    /// [`SNAPSHOT_BATCH_CAP`] shingles), the frequency snapshot is taken from the whole
    /// batch up front instead of re-ranking repeatedly while the index grows. Results
    /// are the same; only the work differs. Larger batches keep the doubling rebuilds,
    /// since a sampled snapshot ranks many common shingles as rare.
    pub fn add_batch(&mut self, chunks: &[String]) -> Vec<Option<IndexMatch>> {
        // About one shingle per word; words average about six bytes.
        let estimate = chunks.iter().map(String::len).sum::<usize>() / 6;
        if !self.config.near_duplicates
            || !self.is_empty()
            || estimate < self.rebuild_floor
            || estimate > self.batch_cap
        {
            return chunks
                .iter()
                .map(|chunk| self.check_and_add(chunk))
                .collect();
        }
        let prepared: Vec<(Option<u128>, Vec<u64>)> = chunks
            .iter()
            .map(|chunk| {
                let normalized = self.normalize(chunk);
                (self.normalized_key(&normalized), shingle_set(&normalized))
            })
            .collect();
        let sample: Vec<u64> = prepared
            .iter()
            .flat_map(|(_, set)| set.iter().copied())
            .collect();
        self.rebuild_with(&sample);
        // Every shingle of the batch is ranked; re-rank once retained content doubles
        // beyond what the snapshot covered.
        self.next_rebuild = (sample.len() * 2).max(self.rebuild_floor);
        drop(sample);
        chunks
            .iter()
            .zip(prepared)
            .map(|(chunk, (key, set))| self.check_and_add_prepared(chunk, key, || set))
            .collect()
    }

    fn normalize(&self, chunk: &str) -> String {
        if self.config.normalized || self.config.near_duplicates {
            normalize_for_dedupe(chunk)
        } else {
            String::new()
        }
    }

    fn normalized_key(&self, normalized: &str) -> Option<u128> {
        (self.config.normalized && !normalized.is_empty()).then(|| hash128(normalized))
    }

    fn check_and_add_prepared(
        &mut self,
        chunk: &str,
        normalized_key: Option<u128>,
        query: impl FnOnce() -> Vec<u64>,
    ) -> Option<IndexMatch> {
        let config = &self.config;
        let exact_key = config.exact.then(|| hash128(chunk));

        if let Some(&id) = exact_key.and_then(|key| self.exact.get(&key)) {
            return Some(IndexMatch {
                retained_id: id as usize,
                kind: "exact",
                similarity: 1.0,
            });
        }
        if let Some(&id) = normalized_key.and_then(|key| self.normalized.get(&key)) {
            return Some(IndexMatch {
                retained_id: id as usize,
                kind: "normalized",
                similarity: 1.0,
            });
        }

        let query = query();
        let prefix = self.prefix(&query);
        if let Some((id, similarity)) = self.find_near(&query, &prefix) {
            return Some(IndexMatch {
                retained_id: id,
                kind: "near_duplicate",
                similarity: round_similarity(similarity),
            });
        }

        let id = self.len() as u32;
        if let Some(key) = exact_key {
            self.exact.entry(key).or_insert(id);
        }
        if let Some(key) = normalized_key {
            self.normalized.entry(key).or_insert(id);
        }
        for hash in prefix {
            self.link(hash, id);
        }
        self.shingles.extend_from_slice(&query);
        self.offsets.push(self.shingles.len());
        self.visited.push(u32::MAX);
        if self.shingles.len() >= self.next_rebuild {
            self.rebuild();
        }
        None
    }

    fn link(&mut self, hash: u64, record: u32) {
        let next = self.heads.insert(hash, self.links.len() as u32);
        self.links.push((record, next.unwrap_or(NO_LINK)));
    }

    /// The `|s| - ceil(t * |s|) + 1` rarest shingles of `set` under the current snapshot.
    fn prefix(&self, set: &[u64]) -> Vec<u64> {
        let length = prefix_length(set.len(), self.config.near_duplicate_threshold);
        let mut ranked: Vec<(u32, u64)> = set
            .iter()
            .map(|hash| (self.frequency.get(hash).copied().unwrap_or(0), *hash))
            .collect();
        if length < ranked.len() {
            ranked.select_nth_unstable(length);
            ranked.truncate(length);
        }
        ranked.into_iter().map(|(_, hash)| hash).collect()
    }

    /// Takes a new frequency snapshot and re-indexes every retained prefix under it.
    fn rebuild(&mut self) {
        self.rebuild_with(&[]);
    }

    /// [`rebuild`](Self::rebuild), also counting `upcoming` shingles in the snapshot.
    fn rebuild_with(&mut self, upcoming: &[u64]) {
        // Sorting a copy keeps the peak far below a map holding every distinct shingle.
        let mut sorted = Vec::with_capacity(self.shingles.len() + upcoming.len());
        sorted.extend_from_slice(&self.shingles);
        sorted.extend_from_slice(upcoming);
        sorted.sort_unstable();
        self.frequency = ShingleMap::default();
        for run in sorted.chunk_by(|a, b| a == b).filter(|run| run.len() > 1) {
            self.frequency.insert(run[0], run.len() as u32);
        }
        drop(sorted);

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
            let mut link = self.heads.get(hash).copied().unwrap_or(NO_LINK);
            while link != NO_LINK {
                let (record, next) = self.links[link as usize];
                link = next;
                let record = record as usize;
                if self.visited[record] == self.query_stamp {
                    continue;
                }
                self.visited[record] = self.query_stamp;

                let candidate = &self.shingles[self.offsets[record]..self.offsets[record + 1]];
                let (shorter, longer) = if query.len() < candidate.len() {
                    (query.len(), candidate.len())
                } else {
                    (candidate.len(), query.len())
                };
                if (shorter as f64) < threshold * longer as f64 - 1e-9 {
                    continue;
                }
                let similarity = jaccard(query, candidate);
                if similarity < threshold {
                    continue;
                }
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
}

/// 128-bit key from two independently seeded SipHash lanes; a collision would wrongly drop a
/// chunk, which at this width is not a practical concern.
fn hash128(text: &str) -> u128 {
    let lane = |seed: u8| {
        let mut hasher = DefaultHasher::new();
        hasher.write_u8(seed);
        hasher.write(text.as_bytes());
        hasher.finish()
    };
    (u128::from(lane(0)) << 64) | u128::from(lane(1))
}

fn prefix_length(set_size: usize, threshold: f64) -> usize {
    // Round the required overlap down (never up) so the prefix can only be longer than needed.
    let required = ((threshold * set_size as f64) - 1e-9).ceil().max(0.0) as usize;
    (set_size - required.min(set_size) + 1).min(set_size)
}

fn jaccard(left: &[u64], right: &[u64]) -> f64 {
    let (mut i, mut j, mut intersection) = (0, 0, 0usize);
    while i < left.len() && j < right.len() {
        match left[i].cmp(&right[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                intersection += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = left.len() + right.len() - intersection;
    if union == 0 {
        return 0.0;
    }
    intersection as f64 / union as f64
}

#[allow(dead_code)]
pub fn dedupe_chunks(chunks: &[String], near_duplicate_threshold: f64) -> DedupeOutput {
    dedupe_chunks_with_config(
        chunks,
        DedupeConfig {
            near_duplicate_threshold,
            ..DedupeConfig::default()
        },
    )
}

pub fn dedupe_chunks_with_config(chunks: &[String], config: DedupeConfig) -> DedupeOutput {
    let mut retained_chunks = Vec::new();
    let mut retained_indices = Vec::new();
    let mut removed_chunks = Vec::new();
    let mut duplicate_metadata: Vec<DuplicateMetadata> = Vec::new();
    let mut duplicate_groups: Vec<DuplicateGroup> = Vec::new();
    let mut group_index: HashMap<usize, usize> = HashMap::new(); // retained_index -> groups vec index
    let mut lookup = LookupIndex::default();

    // Normalization and shingling are skipped entirely when the modes that need them are off.
    let normalized: Vec<String> = if config.normalized || config.near_duplicates {
        chunks
            .iter()
            .map(|chunk| normalize_for_dedupe(chunk))
            .collect()
    } else {
        Vec::new()
    };
    let mut near_index = config
        .near_duplicates
        .then(|| NearDuplicateIndex::new(&normalized, config.near_duplicate_threshold));

    for (index, chunk) in chunks.iter().enumerate() {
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
            removed_chunks.push(chunk.clone());
            let metadata = DuplicateMetadata {
                index,
                chunk: chunk.clone(),
                retained_index: duplicate.retained_index,
                retained_chunk: chunks[duplicate.retained_index].clone(),
                kind: duplicate.kind.to_string(),
                similarity: duplicate.similarity,
            };
            add_duplicate_to_group(&mut duplicate_groups, &mut group_index, &metadata);
            duplicate_metadata.push(metadata);
            continue;
        }

        if config.exact {
            lookup.exact.entry(chunk.as_str()).or_insert(index);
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
        retained_chunks.push(chunk.clone());
    }

    let total = retained_chunks.len() + removed_chunks.len();
    let duplicate_count = removed_chunks.len();
    let duplicate_ratio = if total == 0 {
        0.0
    } else {
        duplicate_count as f64 / total as f64
    };

    DedupeOutput {
        retained_chunks,
        retained_indices,
        removed_chunks,
        duplicate_count,
        duplicate_ratio,
        duplicate_groups,
        duplicate_metadata,
    }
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

/// Sorted, de-duplicated 3-word shingle hashes; texts shorter than 3 words hash as a whole.
/// Byte-level equivalent of `normalize_for_dedupe` for ASCII input.
fn normalize_ascii(chunk: &str) -> String {
    let mut output = String::with_capacity(chunk.len());
    let mut previous_was_space = true;

    for byte in chunk.bytes() {
        if byte.is_ascii_alphanumeric() || byte == b'_' {
            output.push(char::from(byte.to_ascii_lowercase()));
            previous_was_space = false;
        } else if !previous_was_space {
            output.push(' ');
            previous_was_space = true;
        }
    }

    if output.ends_with(' ') {
        output.pop();
    }
    output
}

fn shingle_set(normalized: &str) -> Vec<u64> {
    let words: Vec<&str> = normalized.split_whitespace().collect();
    let mut hashes: Vec<u64> = if words.len() < 3 {
        if normalized.is_empty() {
            Vec::new()
        } else {
            vec![hash_words(&[normalized])]
        }
    } else {
        words.windows(3).map(hash_words).collect()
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

fn add_duplicate_to_group(
    groups: &mut Vec<DuplicateGroup>,
    group_index: &mut HashMap<usize, usize>,
    metadata: &DuplicateMetadata,
) {
    if let Some(&idx) = group_index.get(&metadata.retained_index) {
        groups[idx].duplicates.push(metadata.clone());
    } else {
        let idx = groups.len();
        group_index.insert(metadata.retained_index, idx);
        groups.push(DuplicateGroup {
            retained_index: metadata.retained_index,
            retained_chunk: metadata.retained_chunk.clone(),
            duplicates: vec![metadata.clone()],
        });
    }
}

fn round_similarity(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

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
            .duplicate_metadata
            .iter()
            .map(|m| (m.index, m.retained_index, m.kind.clone(), m.similarity))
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

            let output = dedupe_chunks_with_config(&chunks, config.clone());

            prop_assert_eq!(summary(&output), reference(&chunks, &config));
            let expected: Vec<String> = output.retained_indices.iter().map(|&i| chunks[i].clone()).collect();
            prop_assert_eq!(output.retained_chunks, expected);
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
                match index.check_and_add(chunk) {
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

        // Batches with up-front (sampled) snapshots must give the same results as adding
        // chunks one at a time.
        #[test]
        fn batched_index_matches_brute_force(
            docs in proptest::collection::vec(
                proptest::collection::vec(prop::sample::select(vec!["alpha", "Beta", "gamma", "delta", "eps", "zeta", "eta"]), 0..12),
                0..40,
            ),
            batch in 1usize..20,
            threshold in 0.0f64..=1.0,
            floor in 1usize..40,
            cap in 1usize..30,
        ) {
            let chunks: Vec<String> = docs.iter().map(|words| words.join(" ")).collect();
            let config = DedupeConfig { near_duplicate_threshold: threshold, exact: true, normalized: true, near_duplicates: true };

            let mut index = DedupeIndex::with_rebuild_floor(config.clone(), floor);
            index.batch_cap = cap;
            let mut retained: Vec<usize> = Vec::new();
            let mut removed = Vec::new();
            for (start, part) in chunks.chunks(batch).enumerate().map(|(i, part)| (i * batch, part)) {
                for (offset, found) in index.add_batch(part).into_iter().enumerate() {
                    match found {
                        Some(found) => removed.push((
                            start + offset,
                            retained[found.retained_id],
                            found.kind.to_string(),
                            found.similarity,
                        )),
                        None => retained.push(start + offset),
                    }
                }
            }

            prop_assert_eq!(removed, reference(&chunks, &config));
        }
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

        let output = dedupe_chunks_with_config(&chunks, config);

        assert!(output
            .duplicate_metadata
            .iter()
            .all(|m| m.retained_index == 0));
    }
}
