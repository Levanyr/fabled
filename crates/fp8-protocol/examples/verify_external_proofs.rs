//! Verify PlainProofV4 files produced by another miner with the official zk-pow v4 verifier.
//! Usage: verify_external_proofs <dir>   (dir holds <name>.header (76-byte hex), <name>.bits (compact hex),
//! <name>.proof (raw PlainProofV4 bytes)). Each proof is also checked with one flipped bit (must be rejected).
use fp8_protocol::v4_bridge::verify_plain_proof_v4;
use zk_pow::v4::api::plain_proof::PlainProofV4;

fn hex(s: &str) -> Vec<u8> {
    let s = s.trim();
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn main() {
    let dir = std::env::args().nth(1).expect("dir");
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension()? == "proof").then(|| p.with_extension(""))
        })
        .collect();
    names.sort();
    let (mut ok, mut bad) = (0, 0);
    for base in names {
        let header = hex(&std::fs::read_to_string(base.with_extension("header")).unwrap());
        let bits = u32::from_str_radix(
            std::fs::read_to_string(base.with_extension("bits"))
                .unwrap()
                .trim(),
            16,
        )
        .unwrap();
        let raw = std::fs::read(base.with_extension("proof")).unwrap();
        let proposed = zk_pow::v4::api::primitives::IncompleteBlockHeader::from_bytes(&header)
            .expect("header");
        let res = PlainProofV4::from_bytes(&raw)
            .and_then(|p| verify_plain_proof_v4(&proposed, &p, Some(bits)));
        let mut tampered = raw.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 1;
        let neg = PlainProofV4::from_bytes(&tampered)
            .and_then(|p| verify_plain_proof_v4(&proposed, &p, Some(bits)));
        println!(
            "{} bytes={} verify={} tamper_rejected={}",
            base.display(),
            raw.len(),
            match &res {
                Ok(()) => "ACCEPTED".to_string(),
                Err(e) => format!("REJECTED: {e:#}"),
            },
            neg.is_err()
        );
        if res.is_ok() { ok += 1 } else { bad += 1 }
    }
    println!("accepted={ok} rejected={bad}");
}
