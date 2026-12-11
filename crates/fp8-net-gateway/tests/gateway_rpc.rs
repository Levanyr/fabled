//! Loopback TCP and Unix Domain Socket integration tests against strict
//! `pearl-gateway` JSON-RPC 2.0 schemas (`schemas.py`) plus live GPU hit submission.

use std::collections::HashSet;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
#[cfg(unix)]
use std::os::unix::net::UnixListener;
use std::sync::{Arc, Mutex};
use std::thread;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use fp8_cuda_sys::{Fp8GemmConfig, Fp8PipelineConfig, GpuPipeline};
use fp8_net_gateway::{
    GatewayClient, GatewayEndpoint, GatewayMiningJob, GatewaySource, RPC_ERR_MINING_PAUSED,
};
use fp8_protocol::{
    JobSource,
    v4_bridge::{build_dense_plain_proof_v4, verify_plain_proof_v4},
};
use serde_json::{Value, json};
use zk_pow::v4::api::{
    plain_proof::PlainProofV4,
    primitives::{BlockHeader, IncompleteBlockHeader},
    public_params::HashId,
};

struct MockGatewayState {
    paused: bool,
    force_drop_next: bool,
    jobs: Vec<GatewayMiningJob>,
    served_jobs: usize,
    submitted_proofs: Vec<(PlainProofV4, GatewayMiningJob)>,
}

fn validate_jsonrpc_strict(v: &Value) -> std::result::Result<(String, Value, Value), String> {
    let obj = v.as_object().ok_or("request must be JSON object")?;
    let keys: HashSet<&str> = obj.keys().map(String::as_str).collect();
    for req in ["jsonrpc", "method", "id"] {
        if !keys.contains(req) {
            return Err(format!("missing required key {req}"));
        }
    }
    for k in &keys {
        if !matches!(*k, "jsonrpc" | "method" | "params" | "id") {
            return Err(format!("unexpected envelope key {k}"));
        }
    }
    if obj["jsonrpc"].as_str() != Some("2.0") {
        return Err("jsonrpc must be '2.0'".into());
    }
    let method = obj["method"]
        .as_str()
        .ok_or("method must be string")?
        .to_string();
    let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));
    Ok((method, params, obj["id"].clone()))
}

// Safe generic line loop without unsafe pointer casts
fn serve_connection<R: std::io::Read, W: std::io::Write>(
    reader: R,
    mut writer: W,
    state: Arc<Mutex<MockGatewayState>>,
) {
    let mut br = BufReader::new(reader);
    loop {
        let mut line = String::new();
        match br.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        {
            let mut st = state.lock().unwrap();
            if st.force_drop_next {
                st.force_drop_next = false;
                break; // Simulate sudden server disconnect to verify auto-reconnect
            }
        }

        let req: Value = serde_json::from_str(line.trim_end()).expect("valid request JSON");
        let (method, params, id) = validate_jsonrpc_strict(&req).expect("strict JSON-RPC envelope");

        let resp = match method.as_str() {
            "getMiningInfo" => {
                let p_obj = params.as_object().expect("params object");
                assert!(
                    p_obj.is_empty(),
                    "getMiningInfo has additionalProperties: false"
                );
                let mut st = state.lock().unwrap();
                if st.paused {
                    json!({
                        "jsonrpc": "2.0",
                        "error": { "code": RPC_ERR_MINING_PAUSED, "message": "mining_paused" },
                        "id": id,
                    })
                } else {
                    let idx = st.served_jobs.min(st.jobs.len() - 1);
                    st.served_jobs += 1;
                    let job = st.jobs[idx].clone();
                    json!({
                        "jsonrpc": "2.0",
                        "result": job,
                        "id": id,
                    })
                }
            }
            "submitPlainProof" => {
                let p_obj = params.as_object().expect("submit params object");
                assert_eq!(p_obj.len(), 2, "submitPlainProof has exactly 2 params");
                assert!(p_obj.contains_key("plain_proof") && p_obj.contains_key("mining_job"));
                let mj = p_obj["mining_job"].as_object().expect("mining_job object");
                for req_k in ["incomplete_header_bytes", "target", "cert_version"] {
                    assert!(mj.contains_key(req_k), "missing {req_k}");
                }
                for k in mj.keys() {
                    assert!(
                        matches!(
                            k.as_str(),
                            "incomplete_header_bytes"
                                | "target"
                                | "cert_version"
                                | "ancestor_headers"
                        ),
                        "unexpected mining_job key {k}"
                    );
                }

                let proof_bytes = BASE64
                    .decode(p_obj["plain_proof"].as_str().unwrap().as_bytes())
                    .unwrap();
                let plain = PlainProofV4::from_bytes(&proof_bytes).unwrap();
                let wire_job: GatewayMiningJob =
                    serde_json::from_value(p_obj["mining_job"].clone()).unwrap();
                let proposed = wire_job.proposed_header().unwrap();
                let share_nbits = wire_job.effective_share_nbits().unwrap();
                verify_plain_proof_v4(&proposed, &plain, Some(share_nbits))
                    .expect("mock gateway verified submitted GPU PlainProofV4");

                state
                    .lock()
                    .unwrap()
                    .submitted_proofs
                    .push((plain, wire_job));
                json!({
                    "jsonrpc": "2.0",
                    "result": "submitted",
                    "id": id,
                })
            }
            other => panic!("unexpected method {other}"),
        };

        writeln!(writer, "{}", serde_json::to_string(&resp).unwrap()).unwrap();
        writer.flush().unwrap();
    }
}

fn make_wire_job(
    proposed: &IncompleteBlockHeader,
    ancestors: &[BlockHeader],
    target_dec: &str,
) -> GatewayMiningJob {
    GatewayMiningJob {
        incomplete_header_bytes: BASE64.encode(proposed.to_bytes()),
        target: serde_json::from_str::<Value>(target_dec)
            .unwrap()
            .as_number()
            .unwrap()
            .clone(),
        cert_version: 4,
        ancestor_headers: ancestors
            .iter()
            .map(|h| BASE64.encode(h.to_bytes()))
            .collect(),
    }
}

#[test]
fn gateway_tcp_reconnect_paused_ancestor_window_and_gpu_submit() {
    if fp8_cuda_sys::STUB_KERNELS {
        eprintln!("skipped: stub-kernels build has no GPU kernels");
        return;
    }
    let grandparent = BlockHeader {
        incomplete: IncompleteBlockHeader {
            version: 4,
            prev_block: [0x11; 32],
            merkle_root: [0x22; 32],
            timestamp: 1_770_000_000,
            nbits: 0x1e020000,
        },
        proof_commitment: [0x33; 32],
    };
    let parent = BlockHeader {
        incomplete: IncompleteBlockHeader {
            version: 4,
            prev_block: grandparent.block_hash(),
            merkle_root: [0x44; 32],
            timestamp: 1_770_000_194,
            nbits: 0x1e020000,
        },
        proof_commitment: [0x55; 32],
    };
    let proposed1 = IncompleteBlockHeader {
        version: 4,
        prev_block: parent.block_hash(),
        merkle_root: [0x66; 32],
        timestamp: 1_770_000_388,
        nbits: 0x1e020000,
    };
    let tip = BlockHeader {
        incomplete: proposed1,
        proof_commitment: [0x77; 32],
    };
    let proposed2 = IncompleteBlockHeader {
        version: 4,
        prev_block: tip.block_hash(),
        merkle_root: [0x88; 32],
        timestamp: 1_770_000_582,
        nbits: 0x1e020000,
    };

    // Full 256-bit decimal target test to confirm lossless arbitrary_precision parsing.
    let target_256 = "68899573634592170001746403784699596993356022988844615888149574223003648";
    let job1 = make_wire_job(&proposed1, &[parent, grandparent], target_256);
    let job2 = make_wire_job(&proposed2, &[tip, parent, grandparent], target_256);

    let state = Arc::new(Mutex::new(MockGatewayState {
        paused: true,
        force_drop_next: false,
        jobs: vec![job1.clone(), job2],
        served_jobs: 0,
        submitted_proofs: Vec::new(),
    }));

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st_srv = Arc::clone(&state);
    let srv = thread::spawn(move || {
        for stream in listener.incoming().take(2) {
            let s = stream.unwrap();
            let s_r = s.try_clone().unwrap();
            let st_conn = Arc::clone(&st_srv);
            serve_connection(s_r, s, st_conn);
            if st_srv.lock().unwrap().submitted_proofs.len() >= 1 {
                break;
            }
        }
    });

    let mut source = GatewaySource::new(format!("tcp://{addr}"))
        .unwrap()
        .with_geometry(128, 128, 1024);
    // 1. MiningPausedError -> Ok(None)
    assert!(source.poll_job().unwrap().is_none());

    // 2. Unpause & trigger server EOF disconnect on next call to exercise auto-reconnect
    {
        let mut st = state.lock().unwrap();
        st.paused = false;
        st.force_drop_next = true;
    }
    let mj1 = source
        .poll_job()
        .unwrap()
        .expect("expected job1 after auto-reconnect");
    assert_eq!(mj1.proposed_header, proposed1);
    assert_eq!(mj1.ancestor_header, parent);
    assert!(mj1.ancestor_chain.is_empty());
    assert_eq!(
        source
            .latest_wire_job()
            .unwrap()
            .target_u256()
            .unwrap()
            .to_string(),
        target_256
    );

    // 3. Second job advances tip but keeps `parent` in STATE_WINDOW_DEPTH -> retained with chain = [tip]
    let mj2 = source.poll_job().unwrap().expect("expected job2");
    assert_eq!(mj2.proposed_header, proposed2);
    assert_eq!(mj2.ancestor_header, parent);
    assert_eq!(mj2.ancestor_chain.len(), 1);
    assert_eq!(mj2.ancestor_chain[0], tip);

    // 4. Mine real GPU hit for mj2 and submit over TCP RPC
    let cfg = Fp8PipelineConfig {
        device_idx: 0,
        m: 128,
        n: 128,
        k: 1024,
        lottery_h: 4,
        lottery_w: 128,
        chunk_len: 1024,
        gemm_cfg: Fp8GemmConfig::default(),
        vram_budget_bytes: 512 * 1024 * 1024,
    };
    let mut pipe = GpuPipeline::new(cfg).unwrap();
    pipe.clear_hits().unwrap();
    pipe.update_job_from_headers(
        1,
        &mj2.proposed_header,
        &mj2.ancestor_header,
        0xFACE_B00C_0001,
        mj2.block_nbits,
        true,
    )
    .unwrap();
    pipe.run_rounds(0, 8, true).unwrap();
    let (hits, ovf) = pipe.poll_hits(64).unwrap();
    assert_eq!(ovf, 0);
    assert!(!hits.is_empty());
    let hit = hits[0];
    let openings = pipe.extract_opening_for_hit(&hit).unwrap();
    let proof = build_dense_plain_proof_v4(
        mj2.ancestor_header,
        mj2.ancestor_chain.clone(),
        128,
        128,
        1024,
        4,
        128,
        HashId::from_chunk_len(cfg.chunk_len as usize).unwrap(),
        openings.a_values,
        openings.a_scales,
        openings.b_values,
        openings.b_scales,
    );

    let wire_job = source.latest_wire_job().unwrap().clone();
    let verified =
        fp8_protocol::v4_bridge::VerifiedPlainProofV4::verify(&mj2.proposed_header, proof, None)
            .unwrap();
    let accepted = source
        .client_mut()
        .submit_verified_plain_proof_v4(&verified, &wire_job)
        .unwrap();
    assert!(accepted);

    drop(source);
    srv.join().unwrap();
    assert_eq!(state.lock().unwrap().submitted_proofs.len(), 1);
}

#[cfg(unix)]
#[test]
fn gateway_unix_domain_socket_get_mining_info() {
    let sock_path = std::env::temp_dir().join(format!("fp8_gw_test_{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&sock_path);

    let parent = BlockHeader::default();
    let proposed = IncompleteBlockHeader {
        prev_block: parent.block_hash(),
        nbits: 0x1e020000,
        ..Default::default()
    };
    let job = make_wire_job(&proposed, &[parent], "123456789012345678901234567890");
    let state = Arc::new(Mutex::new(MockGatewayState {
        paused: false,
        force_drop_next: false,
        jobs: vec![job],
        served_jobs: 0,
        submitted_proofs: Vec::new(),
    }));

    let listener = UnixListener::bind(&sock_path).unwrap();
    let st_srv = Arc::clone(&state);
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let sr = stream.try_clone().unwrap();
        serve_connection(sr, stream, st_srv);
    });

    let ep_str = format!("unix://{}", sock_path.display());
    assert!(matches!(
        GatewayEndpoint::parse(&ep_str).unwrap(),
        GatewayEndpoint::Unix(_)
    ));
    let mut client = GatewayClient::from_endpoint_str(&ep_str).unwrap();
    let got = client.get_mining_info().unwrap().expect("job");
    assert_eq!(got.proposed_header().unwrap(), proposed);
    assert_eq!(got.target.to_string(), "123456789012345678901234567890");

    drop(client);
    srv.join().unwrap();
    let _ = std::fs::remove_file(&sock_path);
}

#[test]
fn m7_gateway_rejects_mismatched_id_and_oversized_line_then_recovers() {
    use std::io::Write as _;

    // Part 1: mismatched JSON-RPC response id on conn 1 triggers drop + transparent reconnect on conn 2.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = thread::spawn(move || {
        // Conn 1: return wrong id (99999)
        {
            let (mut s, _) = listener.accept().unwrap();
            let mut br = BufReader::new(s.try_clone().unwrap());
            let mut req = String::new();
            let _ = br.read_line(&mut req);
            let _ = writeln!(
                s,
                "{{\"jsonrpc\":\"2.0\",\"error\":{{\"code\":-32001,\"message\":\"paused\"}},\"id\":99999}}"
            );
            let _ = s.flush();
        }
        // Conn 2: return matching id
        {
            let (mut s, _) = listener.accept().unwrap();
            let mut br = BufReader::new(s.try_clone().unwrap());
            let mut req = String::new();
            let _ = br.read_line(&mut req);
            let parsed: Value = serde_json::from_str(&req).unwrap();
            let _ = writeln!(
                s,
                "{}",
                json!({"jsonrpc": "2.0", "error": {"code": RPC_ERR_MINING_PAUSED, "message": "paused"}, "id": parsed["id"]})
            );
            let _ = s.flush();
        }
        // Conn 3 & 4: oversized (>4 MiB) line with no newline causes call_with_reconnect to fail
        // AND drop `self.conn` so conn 5 succeeds cleanly.
        let big = vec![b'a'; 4 * 1024 * 1024 + 64];
        for _ in 0..2 {
            let (mut s, _) = listener.accept().unwrap();
            let mut br = BufReader::new(s.try_clone().unwrap());
            let mut req = String::new();
            let _ = br.read_line(&mut req);
            let _ = s.write_all(&big);
            let _ = s.flush();
        }
        // Conn 5: valid response proving the dead socket was cleared after the 2nd error too.
        {
            let (mut s, _) = listener.accept().unwrap();
            let mut br = BufReader::new(s.try_clone().unwrap());
            let mut req = String::new();
            let _ = br.read_line(&mut req);
            let parsed: Value = serde_json::from_str(&req).unwrap();
            let _ = writeln!(
                s,
                "{}",
                json!({"jsonrpc": "2.0", "error": {"code": RPC_ERR_MINING_PAUSED, "message": "paused"}, "id": parsed["id"]})
            );
            let _ = s.flush();
        }
    });

    let mut client = GatewayClient::from_endpoint_str(&format!("tcp://{addr}")).unwrap();
    // Conn 1 fails id check -> transparent reconnect on Conn 2 succeeds.
    assert!(client.get_mining_info().unwrap().is_none());
    // Conn 3 + Conn 4 both send oversized responses -> returns Err and clears conn.
    assert!(client.get_mining_info().is_err());
    // Conn 5 reconnects cleanly and succeeds.
    assert!(client.get_mining_info().unwrap().is_none());

    drop(client);
    srv.join().unwrap();
}

#[test]
fn gateway_pool_mode_honors_easier_share_target_and_vardiff() {
    let parent = BlockHeader {
        incomplete: IncompleteBlockHeader {
            version: 4,
            prev_block: [0x11; 32],
            merkle_root: [0x22; 32],
            timestamp: 1_770_000_000,
            nbits: 0x0300_0001,
        },
        proof_commitment: [0x55; 32],
    };
    // Proposed header carries strict network block difficulty (0x03000001 -> virtually impossible),
    // while gateway pool mode (#536) supplies an easy pool share target (0x207fffff).
    let proposed = IncompleteBlockHeader {
        version: 4,
        prev_block: parent.block_hash(),
        merkle_root: [0x66; 32],
        timestamp: 1_770_000_194,
        nbits: 0x0300_0001,
    };
    let share_target_easy = zk_pow::v4::api::proof_utils::nbits_to_difficulty(0x207f_ffff);
    let share_target_tighter = zk_pow::v4::api::proof_utils::nbits_to_difficulty(0x1f00_ffff);

    let job_easy = make_wire_job(&proposed, &[parent], &share_target_easy.to_string());
    let job_tighter = make_wire_job(&proposed, &[parent], &share_target_tighter.to_string());
    assert_eq!(job_easy.effective_share_nbits().unwrap(), 0x207f_ffff);
    assert_eq!(job_tighter.effective_share_nbits().unwrap(), 0x1f00_ffff);

    let state = Arc::new(Mutex::new(MockGatewayState {
        paused: false,
        force_drop_next: false,
        jobs: vec![job_easy, job_tighter],
        served_jobs: 0,
        submitted_proofs: Vec::new(),
    }));

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st_srv = Arc::clone(&state);
    let srv = thread::spawn(move || {
        let (s, _) = listener.accept().unwrap();
        let s_r = s.try_clone().unwrap();
        serve_connection(s_r, s, st_srv);
    });

    let mut source = GatewaySource::new(format!("tcp://{addr}"))
        .unwrap()
        .with_geometry(128, 128, 1024);

    let mj1 = source.poll_job().unwrap().expect("pool-mode job 1");
    assert_eq!(mj1.block_nbits, 0x0300_0001);
    assert_eq!(mj1.share_nbits, 0x207f_ffff);

    let mj2 = source.poll_job().unwrap().expect("pool-mode VarDiff job 2");
    assert_eq!(mj2.block_nbits, 0x0300_0001);
    assert_eq!(mj2.share_nbits, 0x1f00_ffff);

    drop(source);
    srv.join().unwrap();
}
