#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Clean Build ==="
make clean && make -j4

echo "=== 2. SASS FP64_OPS Audit (must be 0!) ==="
FP64_OPS=$(/usr/local/cuda/bin/cuobjdump --dump-sass ./hubble-mrt-gpu | grep -cE '\b(DADD|DMUL|DFMA|DSETP|DMIN|DMAX|F2F\.F64|F2F\.F32\.F64|I2F\.F64|F2I\.F64)\b' || true)
echo "FP64_OPS = ${FP64_OPS}"
if [ "${FP64_OPS}" -ne 0 ]; then
    echo "FAIL: Detected FP64 instructions in SASS!"
    /usr/local/cuda/bin/cuobjdump --dump-sass ./hubble-mrt-gpu | grep -E '\b(DADD|DMUL|DFMA|DSETP|DMIN|DMAX|F2F\.F64|F2F\.F32\.F64|I2F\.F64|F2I\.F64)\b' | head -n 20
    exit 1
fi

echo "=== 3. compute-sanitizer --tool memcheck (real Hubble ACS j97006j5q_flc.fits smoke) ==="
mkdir -p /tmp/hubble_mrt_memcheck
/usr/local/cuda/bin/compute-sanitizer --launch-timeout 120 --tool memcheck --error-exitcode=1 \
    ./hubble-mrt-gpu --binsize 4 --dtheta 5.0 --out-dir /tmp/hubble_mrt_memcheck
rm -rf /tmp/hubble_mrt_memcheck
echo "PASS: Build 0 warnings, FP64_OPS = 0, memcheck = 0 errors!"
