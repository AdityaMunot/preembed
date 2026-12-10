use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::fasthash::FnvBuildHasher;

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

/// Shingles per slab: 8 MiB. A record never spans slabs; one larger than this gets its own.
const SLAB_SHINGLES: usize = 1 << 20;

/// Append-only shingle sets in fixed-size slabs. A single `Vec` doubling to hold every
/// retained shingle briefly needs old plus new capacity on reallocation (up to 3x the live
/// data at 100 MB scale); slabs bound that overhead to one slab.
struct ShingleStore {
    slabs: Vec<Vec<u64>>,
    /// Per record: `(slab, start)`; the record ends at the next record's start in the same
    /// slab, or at the slab's end.
    starts: Vec<(u32, u32)>,
    len: usize,
    /// Shingles per slab; lowered in tests.
    slab_size: usize,
}

impl Default for ShingleStore {
    fn default() -> Self {
        Self {
            slabs: Vec::new(),
            starts: Vec::new(),
            len: 0,
            slab_size: SLAB_SHINGLES,
        }
    }
}

impl ShingleStore {
    fn push(&mut self, set: &[u64]) {
        let fits = self
            .slabs
            .last()
            .is_some_and(|slab| slab.len() + set.len() <= self.slab_size);
        if !fits {
            self.slabs.push(Vec::new());
        }
        let slab_id = (self.slabs.len() - 1) as u32;
        let slab = self.slabs.last_mut().expect("a slab was just ensured");
        let needed = slab.len() + set.len();
        if needed > slab.capacity() {
            // Double, but never past the slab size, so slabs are not over-allocated.
            let target = (slab.capacity() * 2).clamp(needed, self.slab_size.max(needed));
            slab.reserve_exact(target - slab.len());
        }
        // Slabs hold at most `slab_size` or one record's shingles, both below u32::MAX.
        self.starts.push((slab_id, slab.len() as u32));
        slab.extend_from_slice(set);
        self.len += set.len();
    }

    fn get(&self, record: usize) -> &[u64] {
        let (slab, start) = self.starts[record];
        let slab_data = &self.slabs[slab as usize];
        let end = match self.starts.get(record + 1) {
            Some(&(next_slab, next_start)) if next_slab == slab => next_start as usize,
            _ => slab_data.len(),
        };
        &slab_data[start as usize..end]
    }

    /// Total shingles across records.
    fn len(&self) -> usize {
        self.len
    }

    fn iter(&self) -> impl Iterator<Item = &u64> {
        self.slabs.iter().flatten()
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

/// End of a posting list; also the one id value records and links never take.
const NO_LINK: u32 = u32::MAX;

/// Retained shingles that must accumulate before the first re-ranking.
const DEFAULT_REBUILD_FLOOR: usize = 1 << 15;
/// Frequency sketch size bounds, in bits of slot index: 64 KB to 64 MB of counters.
const MIN_SKETCH_BITS: u32 = 16;
const MAX_SKETCH_BITS: u32 = 26;

/// A [`DedupeIndex`] cannot hold more than `u32::MAX - 1` retained chunks or posting links.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexFull;

impl std::fmt::Display for IndexFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "dedupe index is full: at most {} retained chunks and posting links",
            NO_LINK - 1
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
/// approximate shingle frequencies among retained chunks: saturating 8-bit counters indexed
/// by the top bits of the shingle hash (a shingle sharing a slot with others counts as more
/// frequent), ties broken by hash. Prefix filtering is exact for any one total order shared
/// by the indexed records and the query, so results match brute force whatever the snapshot
/// is; only speed depends on it. When the retained shingles have doubled since the
/// snapshot, the counters are rebuilt in one linear pass and every prefix is re-indexed
/// under them, which keeps total rebuild work linear in the retained content.
///
/// Memory is proportional to retained content: 8 bytes per distinct shingle of each retained
/// chunk, postings for the prefix shingles (about a tenth of them at the default threshold),
/// two 16-byte keys per retained chunk, and the counters (about two slots per retained
/// shingle, at most 64 MB). Exact and normalized lookups compare 128-bit hashes instead of
/// keeping the text.
pub struct DedupeIndex {
    config: DedupeConfig,
    exact: HashMap<u128, u32, FnvBuildHasher>,
    normalized: HashMap<u128, u32, FnvBuildHasher>,
    /// All retained shingle sets; `shingles.get(i)` is record `i`.
    shingles: ShingleStore,
    /// Frozen frequency counters; empty (every shingle ranks 0) until the first rebuild.
    frequency: Vec<u8>,
    /// `hash >> frequency_shift` is a shingle's counter slot.
    frequency_shift: u32,
    /// Posting lists as linked lists: `heads[shingle]` indexes `links`, whose entries are
    /// `(record, next link)`. Far smaller than a `Vec` per shingle, since most are singletons.
    heads: ShingleMap<u32>,
    links: Vec<(u32, u32)>,
    visited: Vec<u32>,
    query_stamp: u32,
    rebuild_floor: usize,
    next_rebuild: usize,
    /// Most records and links the index may hold (below [`NO_LINK`]); lowered in tests.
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
            shingles: ShingleStore::default(),
            frequency: Vec::new(),
            frequency_shift: 64,
            heads: ShingleMap::default(),
            links: Vec::new(),
            visited: Vec::new(),
            query_stamp: 0,
            rebuild_floor,
            next_rebuild: rebuild_floor,
            capacity: NO_LINK as usize,
            max_sketch_bits: MAX_SKETCH_BITS,
        }
    }

    /// Number of retained chunks.
    pub fn len(&self) -> usize {
        self.shingles.starts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the duplicate match for `chunk`, or retains it and returns `None`.
    ///
    /// Fails, leaving the index unchanged, if retaining the chunk would exceed the index's
    /// `u32` record or posting-link ids.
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

        if self.len() >= self.capacity || self.links.len() + prefix.len() > self.capacity {
            return Err(IndexFull);
        }
        // Both fit below NO_LINK, checked above.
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
        self.shingles.push(&query);
        self.visited.push(u32::MAX);
        if self.shingles.len() >= self.next_rebuild {
            self.rebuild();
        }
        Ok(None)
    }

    /// Callers keep `links.len()` below [`NO_LINK`] (checked in `check_and_add`).
    fn link(&mut self, hash: u64, record: u32) {
        let next = self.heads.insert(hash, self.links.len() as u32);
        self.links.push((record, next.unwrap_or(NO_LINK)));
    }

    #[inline]
    fn rank(&self, hash: u64) -> u8 {
        if self.frequency.is_empty() {
            0
        } else {
            self.frequency[(hash >> self.frequency_shift) as usize]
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
        self.frequency.resize(1 << bits, 0);
        for &hash in self.shingles.iter() {
            let slot = &mut self.frequency[(hash >> self.frequency_shift) as usize];
            *slot = slot.saturating_add(1);
        }

        // Prefix lengths depend only on set sizes, so re-indexing makes exactly as many
        // links as before: ids stay below NO_LINK.
        self.heads.clear();
        self.links.clear();
        for record in 0..self.len() {
            let set = self.shingles.get(record);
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

                let candidate = self.shingles.get(record);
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
    let mut retained_indices = Vec::new();
    let mut duplicates: Vec<DuplicateMetadata> = Vec::new();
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
    }

    DedupeOutput {
        retained_indices,
        duplicates,
        duplicate_groups,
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

            let output = dedupe_chunks_with_config(&chunks, config.clone());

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
            slab_size in 1usize..16,
        ) {
            let chunks: Vec<String> = docs.iter().map(|words| words.join(" ")).collect();
            let config = DedupeConfig { near_duplicate_threshold: threshold, exact, normalized, near_duplicates: true };

            let mut index = DedupeIndex::with_rebuild_floor(config.clone(), floor);
            // Small slabs spread records over many slabs, and some records exceed a slab.
            index.shingles.slab_size = slab_size;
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
            prop_assert_eq!(summary(&dedupe_chunks_with_config(&chunks, config.clone())), removed);
        }
    }

    #[test]
    fn full_index_errors_without_changing_state() {
        let mut index = DedupeIndex::new(DedupeConfig::default());
        index.capacity = 2;
        assert_eq!(index.check_and_add("one two three four"), Ok(None));
        assert_eq!(index.check_and_add("five six seven eight"), Ok(None));

        assert_eq!(
            index.check_and_add("nine ten eleven twelve"),
            Err(IndexFull)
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
            Err(IndexFull)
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

        let output = dedupe_chunks_with_config(&chunks, config);

        assert!(output.duplicates.iter().all(|m| m.retained_index == 0));
    }
}
