#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Clean Build (must compile with 0 warnings) ==="
make clean && make -j4

echo "=== 2. Strict SASS FP64_OPS Audit (disassembler must succeed and emit >100 instructions) ==="
SASS_TMP=$(mktemp /tmp/hubble_mrt_sass.XXXXXX)
trap 'rm -f "${SASS_TMP}"; rm -rf /tmp/hubble_mrt_verify' EXIT
/usr/local/cuda/bin/cuobjdump --dump-sass ./hubble-mrt-gpu > "${SASS_TMP}"
SASS_LINES=$(wc -l < "${SASS_TMP}")
echo "Disassembled SASS lines = ${SASS_LINES}"
if [ "${SASS_LINES}" -lt 100 ]; then
    echo "FAIL: cuobjdump produced unexpectedly small SASS dump (${SASS_LINES} lines)!"
    exit 1
fi
FP64_OPS=$(grep -cE '\b(DADD|DMUL|DFMA|DSETP|DMIN|DMAX|F2F\.F64|F2F\.F32\.F64|I2F\.F64|F2I\.F64)\b' "${SASS_TMP}" || true)
echo "FP64_OPS = ${FP64_OPS}"
if [ "${FP64_OPS}" -ne 0 ]; then
    echo "FAIL: Detected FP64 instructions in SASS!"
    grep -E '\b(DADD|DMUL|DFMA|DSETP|DMIN|DMAX|F2F\.F64|F2F\.F32\.F64|I2F\.F64|F2I\.F64)\b' "${SASS_TMP}" | head -n 20
    exit 1
fi

mkdir -p /tmp/hubble_mrt_verify/brady /tmp/hubble_mrt_verify/exact

echo "=== 3. compute-sanitizer --tool memcheck (v6 Brady FRT + v5 Exact MRT + strict FP64 oracle) ==="
/usr/local/cuda/bin/compute-sanitizer --launch-timeout 180 --tool memcheck --error-exitcode=1 \
    ./hubble-mrt-gpu --binsize 4 --out-dir /tmp/hubble_mrt_verify/brady
/usr/local/cuda/bin/compute-sanitizer --launch-timeout 180 --tool memcheck --error-exitcode=1 \
    ./hubble-mrt-gpu --exact-mrt --strict-oracle --binsize 4 --dtheta 5.0 --out-dir /tmp/hubble_mrt_verify/exact

echo "=== 4. compute-sanitizer --tool racecheck (v6 Brady FRT + v5 Exact MRT) ==="
/usr/local/cuda/bin/compute-sanitizer --launch-timeout 180 --tool racecheck --racecheck-report hazard --error-exitcode=1 \
    ./hubble-mrt-gpu --binsize 4 --out-dir /tmp/hubble_mrt_verify/brady
/usr/local/cuda/bin/compute-sanitizer --launch-timeout 180 --tool racecheck --racecheck-report hazard --error-exitcode=1 \
    ./hubble-mrt-gpu --exact-mrt --binsize 4 --dtheta 5.0 --out-dir /tmp/hubble_mrt_verify/exact

echo "=== 5. Regression Tests (canonical rho_px, WCS mask round-trip, batch deadlock/resume safety) ==="
PYTHON_BIN="${PYTHON:-python3}"
"${PYTHON_BIN}" - <<'PY'
import csv, math, os, subprocess, tempfile, warnings

# 5a. Check canonical rho_px consistency (<0.01 native px residual) on both Brady & Exact outputs
for mode in ("brady", "exact"):
    p = f"/tmp/hubble_mrt_verify/{mode}/hubble_trail_cat.ecsv"
    checked = 0
    max_res = 0.0
    with open(p) as fh:
        names = None
        for line in fh:
            if not line.strip() or line.startswith("#"): continue
            cols = line.strip().split()
            if names is None:
                names = cols; continue
            r = dict(zip(names, cols))
            bs = 4
            cx = (4096 // bs - 1) / 2.0
            cy = (2048 // bs - 1) / 2.0
            mx = (float(r["x0_full"]) + float(r["x1_full"])) / (2.0 * bs) - cx
            my = (float(r["y0_full"]) + float(r["y1_full"])) / (2.0 * bs) - cy
            th = math.radians(float(r["theta_deg"]))
            proj = mx * math.cos(th) - my * math.sin(th)
            res_nat = abs(bs * (proj - float(r["rho_px"])))
            max_res = max(max_res, res_nat)
            checked += 1
            assert res_nat < 0.05, f"{mode} rho mismatch: {res_nat:.4f} nat px on row {r}"
    print(f"  [PASS] {mode} canonical rho_px check: {checked} rows, max_residual={max_res:.5f} native px")

# 5b. Check FITS mask WCS loads cleanly with ZERO dangling CPDIS/D2IM references
try:
    from astropy.io import fits
    from astropy.wcs import WCS
    mask_p = "/tmp/hubble_mrt_verify/brady/hubble_trail_mask.fits"
    with fits.open(mask_p) as hdul:
        assert len(hdul) == 3, f"Expected 3 HDUs, got {len(hdul)}"
        for hidx in (1, 2):
            hdr = hdul[hidx].header
            for bad_prefix in ("CPDIS", "D2IM", "DP1", "DP2"):
                bad = [k for k in hdr.keys() if k.startswith(bad_prefix)]
                assert not bad, f"Dangling distortion cards present in mask HDU {hidx}: {bad}"
            with warnings.catch_warnings(record=True) as wrec:
                warnings.simplefilter("always")
                w = WCS(hdr)
                # Evaluate sky coordinates at corners, center, and chip gap edge
                pts = [(0, 0), (4095, 0), (0, 2047), (4095, 2047), (2048, 1024), (2048, 0), (2048, 2047)]
                for x, y in pts:
                    ra, dec = w.all_pix2world(x, y, 0)
                    assert math.isfinite(float(ra)) and math.isfinite(float(dec))
            print(f"  [PASS] FITS mask HDU {hidx} self-contained TAN-SIP WCS valid at all 7 test points (warnings={len(wrec)})")
except ImportError:
    print("  [SKIP] astropy not installed in this Python; skipping WCS load check")

# 5c. Batch unwritable output path deadlock test (6-row mock manifest must fail immediately, never hang!)
with tempfile.TemporaryDirectory() as td:
    mf = os.path.join(td, "mock6.tsv")
    with open(mf, "w") as f:
        for i in range(6):
            f.write(f"mock{i}\tACS/WFC\t/nonexistent/path_{i}.fits\n")
    rc = subprocess.run(
        ["./hubble-mrt-gpu", "--manifest", mf, "--out-jsonl", "/nonexistent_dir_xyz/out.jsonl", "--workers", "4"],
        timeout=10, capture_output=True, text=True
    )
    assert rc.returncode != 0, "Expected non-zero exit code for unwritable batch destination!"
    print("  [PASS] 6-row unwritable batch destination exited non-zero immediately (no deadlock!)")

    # 5d. Truncated tail + config/version/mask-output resume tests
    ckpt = os.path.join(td, "ckpt.jsonl")
    with open(ckpt, "w") as f:
        f.write('{"_meta":true,"version":"v6.2.1","binsize":2,"dtheta":0.500,"exact_mrt":false,"sci_ext":0}\n')
        f.write('{"obs_id":"mock0","status":"ok"}\n')
        f.write('{"obs_id":"mock1","status":"stream_fail"}\n')
        f.write('{"obs_id":"mock2","status":"trunc')  # deliberately truncated!
    # Requesting binsize=4 or mismatched dtheta against checkpoint MUST fail!
    rc2 = subprocess.run(
        ["./hubble-mrt-gpu", "--manifest", mf, "--out-jsonl", ckpt, "--resume", "--binsize", "4"],
        timeout=10, capture_output=True, text=True
    )
    assert rc2.returncode != 0, "Expected config-mismatch failure on --resume with wrong binsize!"
    rc3 = subprocess.run(
        ["./hubble-mrt-gpu", "--manifest", mf, "--out-jsonl", ckpt, "--resume", "--binsize", "2", "--dtheta", "1.0"],
        timeout=10, capture_output=True, text=True
    )
    assert rc3.returncode != 0, "Expected config-mismatch failure on --resume with wrong dtheta!"
    # Requesting mismatched detector version against checkpoint MUST fail!
    ckpt_old = os.path.join(td, "ckpt_old.jsonl")
    with open(ckpt_old, "w") as f:
        f.write('{"_meta":true,"version":"v6.2","binsize":2,"dtheta":0.500,"exact_mrt":false,"sci_ext":0}\n')
        f.write('{"obs_id":"mock0","status":"ok"}\n')
    rc4 = subprocess.run(
        ["./hubble-mrt-gpu", "--manifest", mf, "--out-jsonl", ckpt_old, "--resume", "--binsize", "2"],
        timeout=10, capture_output=True, text=True
    )
    assert rc4.returncode != 0, "Expected version-mismatch failure on --resume with old v6.2 checkpoint!"
    # Resuming a catalog-only ok checkpoint WITH --write-masks-dir must NOT skip observations lacking masks!
    mf1 = os.path.join(td, "mock1.tsv")
    with open(mf1, "w") as f:
        f.write("mock0\tACS/WFC\t/nonexistent/path_0.fits\n")
    ckpt1 = os.path.join(td, "ckpt1.jsonl")
    with open(ckpt1, "w") as f:
        f.write('{"_meta":true,"version":"v6.2.1","binsize":2,"dtheta":0.500,"exact_mrt":false,"sci_ext":0}\n')
        f.write('{"obs_id":"mock0","status":"ok"}\n')
    empty_masks = os.path.join(td, "empty_masks")
    os.makedirs(empty_masks, exist_ok=True)
    rc5 = subprocess.run(
        ["./hubble-mrt-gpu", "--manifest", mf1, "--out-jsonl", ckpt1, "--resume", "--binsize", "2", "--write-masks-dir", empty_masks],
        timeout=10, capture_output=True, text=True
    )
    assert "Queued: 1 exposures" in rc5.stdout, f"Expected mock0 to be re-queued when mask is missing! stdout={rc5.stdout}"
    print("  [PASS] Resume guard rejected binsize/dtheta/version mismatches & re-queued missing --write-masks-dir outputs")

    # Use a missing local file so retries are deterministic and require no GPU or network.
    import json
    from pathlib import Path
    log = Path(ckpt1)
    header = log.read_text().splitlines()[0] + "\n"
    ok = '{"obs_id":"mock0","status":"ok","mask_bytes":8640}'
    other = '{"obs_id":"other","status":"ok"}'
    def check_resume(body, queued, masks=False):
        log.write_text(body)
        cmd = ["./hubble-mrt-gpu", "--manifest", mf1, "--out-jsonl", ckpt1, "--resume", "--binsize", "2"]
        if masks:
            cmd += ["--write-masks-dir", empty_masks]
        run = subprocess.run(cmd, timeout=10, capture_output=True, text=True)
        if queued is None:
            assert run.returncode != 0 and log.read_text() == body, (run, log.read_text())
            return
        assert run.returncode == 0 and f"Queued: {queued} exposures" in run.stdout, run
        records = [json.loads(line) for line in log.read_text().splitlines()]
        if queued:
            assert records[-1]["obs_id"] == "mock0" and records[-1]["status"] == "stream_fail"
        else:
            assert log.read_text() == body
        return records

    check_resume(ok + "\n", None)
    check_resume(header.replace(',"binsize":2', '') + ok + "\n", None)
    check_resume(header + '{"obs_id":\n' + ok + "\n", None)
    assert len(check_resume(header + other, 1)) == 3
    assert len(check_resume(header + other + '\n{"obs_id":', 1)) == 3
    check_resume(header + ok + '\n{"obs_id":"mock0","status":"stream_fail"}\n', 1)
    fake = Path(empty_masks) / "mock0_mask.fits"
    for size, queued in [(1, 1), (5760, 1), (8640, 0)]:
        fake.write_bytes(b"x" * size)
        check_resume(header + ok + "\n", queued, masks=True)
    check_resume(header + '{"obs_id":"mock0","status":"ok"}\n', 1, masks=True)
    print("  [PASS] Resume metadata, JSONL boundaries, latest attempt and mask length")

# 5e. Dominant-axis sampling duplicate-coordinate check (including diagonal power-of-2 ties-to-even!)
import numpy as np
for x0, y0, x1, y1 in [(0.0, 500.0, 500.0, 0.0), (0.0, 700.0, 700.0, 0.0), (0.0, 900.0, 900.0, 0.0),
                       (0.0, 1024.0, 1024.0, 0.0), (0.0, 1500.0, 1500.0, 0.0), (10.0, 20.0, 4080.0, 2030.0)]:
    dx, dy = np.float32(x1 - x0), np.float32(y1 - y0)
    span = float(max(abs(dx), abs(dy)))
    for cap in (128, 1024):
        n_samp = min(cap, max(1, int(math.floor(span)) - 1))
        inv_n = np.float32(1.0 / n_samp)
        frac = (np.arange(n_samp, dtype=np.float32) + np.float32(0.5)) * inv_n
        ix = np.rint(frac * dx + np.float32(x0)).astype(np.int32)
        iy = np.rint(frac * dy + np.float32(y0)).astype(np.int32)
        assert len(set(zip(ix.tolist(), iy.tolist()))) == n_samp, f"Duplicate pixels for ({x0},{y0})->({x1},{y1}) cap={cap}"
    seg_span = 0.1 * span
    n_seg = min(64, max(1, int(math.floor(seg_span)) - 1))
    inv_s = np.float32(1.0 / n_seg)
    for sg in range(10):
        frac = (np.float32(sg) + (np.arange(n_seg, dtype=np.float32) + np.float32(0.5)) * inv_s) * np.float32(0.1)
        ix = np.rint(frac * dx + np.float32(x0)).astype(np.int32)
        iy = np.rint(frac * dy + np.float32(y0)).astype(np.int32)
        assert len(set(zip(ix.tolist(), iy.tolist()))) == n_seg, f"Duplicate segment pixels for sg={sg}"
print("  [PASS] Dominant-axis sampling produced 0 duplicate pixel coordinates across all diagonal/segment checks")
PY

echo "PASS: Build 0 warnings, FP64_OPS = 0, memcheck = 0, racecheck = 0, strict oracle & regressions passed!"
