use std::{hint::black_box, time::Instant};

use dryoc::classic::{
    crypto_aead_chacha20poly1305_ietf::crypto_aead_chacha20poly1305_ietf_encrypt,
    crypto_sign::{crypto_sign_detached, crypto_sign_seed_keypair, crypto_sign_verify_detached},
};

fn sample(mut operation: impl FnMut(), repetitions: usize) -> f64 {
    for _ in 0..repetitions / 10 {
        operation();
    }
    let start = Instant::now();
    for _ in 0..repetitions {
        operation();
    }
    start.elapsed().as_secs_f64() * 1e9 / repetitions as f64
}

fn main() {
    let seed = [7u8; 32];
    let message = [42u8; 64];
    let (public, secret) = crypto_sign_seed_keypair(&seed);
    let mut signature = [0; 64];
    crypto_sign_detached(&mut signature, &message, &secret).unwrap();
    crypto_sign_verify_detached(&signature, &message, &public).unwrap();
    println!("check signature {signature:02x?}");
    #[cfg(target_arch = "aarch64")]
    println!(
        "cpu sve2={}",
        std::arch::is_aarch64_feature_detected!("sve2")
    );
    let t = sample(
        || {
            black_box(crypto_sign_seed_keypair(black_box(&seed)));
        },
        4000,
    );
    println!("keypair {t:.2}");
    let t = sample(
        || {
            crypto_sign_detached(
                black_box(&mut signature),
                black_box(&message),
                black_box(&secret),
            )
            .unwrap();
            black_box(&signature);
        },
        4000,
    );
    println!("sign {t:.2}");
    let t = sample(
        || {
            crypto_sign_verify_detached(
                black_box(&signature),
                black_box(&message),
                black_box(&public),
            )
            .unwrap();
        },
        3000,
    );
    println!("verify {t:.2}");
    for (size, repetitions) in [(1024, 40000), (65536, 1500)] {
        let plaintext = vec![42; size];
        let mut output = vec![0; size + 16];
        let key = [9; 32];
        let mut nonce = [0u8; 12];
        let mut counter = 0u64;
        let t = sample(
            || {
                nonce[..8].copy_from_slice(&counter.to_le_bytes());
                counter += 1;
                crypto_aead_chacha20poly1305_ietf_encrypt(
                    black_box(&mut output),
                    black_box(&plaintext),
                    None,
                    &nonce,
                    &key,
                )
                .unwrap();
                black_box(&output);
            },
            repetitions,
        );
        println!("check tag{size} {:02x?}", &output[size..]);
        println!("chacha{size} {t:.2}");
    }
}
