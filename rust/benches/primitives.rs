use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use preembed_core::{chunk, clean, dedupe, score};

fn sample_html() -> String {
    "<html><head><script>var x=1;</script><style>body{}</style></head><body>\
     <h1>Title</h1><p>The quick brown fox jumps over the lazy dog. </p>\
     <p>Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor \
     incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud \
     exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat.</p>\
     <nav>Home | About | Contact | Privacy Policy</nav>\
     </body></html>"
        .repeat(20)
}

fn sample_text() -> String {
    "The quick brown fox jumps over the lazy dog. Lorem ipsum dolor sit amet, \
     consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore \
     magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris \
     nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in \
     voluptate velit esse cillum dolore eu fugiat nulla pariatur. "
        .repeat(50)
}

fn sample_chunks(n: usize) -> Vec<String> {
    let text = sample_text();
    let chunks = chunk::chunk_text(&text, 128, 16, true);
    chunks.into_iter().cycle().take(n).collect()
}

fn bench_clean(c: &mut Criterion) {
    let html = sample_html();
    c.bench_function("clean_text", |b| {
        b.iter(|| clean::clean_text(black_box(&html)))
    });
}

fn bench_chunk(c: &mut Criterion) {
    let text = sample_text();
    c.bench_function("chunk_text_512_64", |b| {
        b.iter(|| chunk::chunk_text(black_box(&text), 512, 64, true))
    });
    c.bench_function("chunk_text_128_16", |b| {
        b.iter(|| chunk::chunk_text(black_box(&text), 128, 16, true))
    });
}

fn bench_dedupe(c: &mut Criterion) {
    let chunks_100 = sample_chunks(100);
    let chunks_1000 = sample_chunks(1000);
    let config = dedupe::DedupeConfig::default();

    c.bench_function("dedupe_100_chunks", |b| {
        b.iter(|| dedupe::dedupe_chunks_with_config(black_box(&chunks_100), config.clone()))
    });
    c.bench_function("dedupe_1000_chunks", |b| {
        b.iter(|| dedupe::dedupe_chunks_with_config(black_box(&chunks_1000), config.clone()))
    });
}

fn bench_score(c: &mut Criterion) {
    let chunks_100 = sample_chunks(100);
    let chunks_1000 = sample_chunks(1000);

    c.bench_function("score_100_chunks", |b| {
        b.iter(|| score::score_chunks(black_box(&chunks_100)))
    });
    c.bench_function("score_1000_chunks", |b| {
        b.iter(|| score::score_chunks(black_box(&chunks_1000)))
    });
}

fn bench_normalize(c: &mut Criterion) {
    let text = "The Quick Brown Fox Jumps Over the Lazy Dog! 123 test@example.com";
    c.bench_function("normalize_for_dedupe", |b| {
        b.iter(|| dedupe::normalize_for_dedupe(black_box(text)))
    });
}

criterion_group!(
    benches,
    bench_clean,
    bench_chunk,
    bench_dedupe,
    bench_score,
    bench_normalize
);
criterion_main!(benches);
