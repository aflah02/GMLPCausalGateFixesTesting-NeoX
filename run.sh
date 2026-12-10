#!/usr/bin/env bash
set -euo pipefail

suite=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$suite/../.." && pwd)
cd "$repo"
mkdir -p "$suite/runs"
out=${RESULTS_DIR:-$(mktemp -d "$suite/runs/run-XXXXXXXX")}
mkdir -p "$out"
out=$(cd "$out" && pwd)
python=${NEOX_TEST_PYTHON:-python}
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
base=$(git merge-base HEAD upstream/main)
git rev-parse HEAD > "$out/commit.txt"
echo "$base" > "$out/base.txt"
echo "$out"

record() {
    local name=$1 status=0
    shift
    "$@" > "$out/$name.log" 2>&1 || status=$?
    echo "$status" > "$out/$name.exit"
    tail -n 4 "$out/$name.log"
    return "$status"
}

if (($# == 0)); then set -- cpu base gradients preset hybrid; fi
for group in "$@"; do
    case "$group" in
        cpu|base)
            (
                source_dir=$repo
                tests=(tests/unit/test_gmlp.py)
                if [[ $group == base ]]; then
                    source_dir=$(mktemp -d)
                    trap 'rm -rf -- "$source_dir"' EXIT
                    git archive "$base" | tar -x -C "$source_dir"
                    cp tests/unit/test_gmlp.py "$source_dir/tests/unit/"
                else
                    tests+=(tests/unit/test_text_generation_utils.py)
                fi
                cd "$source_dir"
                export CUDA_VISIBLE_DEVICES= PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
                result=0
                record "$group" "$python" -m pytest -c tests/pytest.ini --rootdir=. \
                    -p no:cacheprovider -v --tb=short "${tests[@]}" \
                    --junitxml="$out/$group.xml" || result=$?
                if [[ $group == base && $result == 1 ]]; then
                    "$python" "$suite/check_base.py" "$out/base.xml"
                else
                    [[ $group == cpu && $result == 0 ]]
                fi
            )
            ;;
        gradients)
            record gradients env CUDA_VISIBLE_DEVICES= PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" \
                "$python" -m pytest -c tests/pytest.ini --rootdir=. -p no:cacheprovider -v \
                --tb=short "$suite/test_gradients.py"
            ;;
        preset)
            record preset env PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" NCCL_SOCKET_IFNAME=lo \
                "$python" -m torch.distributed.run --standalone --nproc-per-node=1 "$suite/preset.py"
            ;;
        hybrid)
            record hybrid env PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" NCCL_SOCKET_IFNAME=lo \
                "$python" -m torch.distributed.run --standalone --nproc-per-node=1 "$suite/verify_hybrid.py"
            ;;
        gpu)
            (
                scratch=$(mktemp -d)
                trap 'rm -rf -- "$scratch"' EXIT
                mkdir "$scratch/base" "$scratch/weights"
                git archive "$base" | tar -x -C "$scratch/base"
                for revision in branch base; do
                    source_dir=$repo
                    if [[ $revision == base ]]; then source_dir=$scratch/base; fi
                    cd "$source_dir"
                    record "$revision-model" env PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}" \
                        NCCL_SOCKET_IFNAME=lo "$python" -m torch.distributed.run --standalone \
                        --nproc-per-node=1 "$suite/model.py" "$revision" "$scratch/weights" "$out" "$source_dir"
                done
                record cached-decode "$python" "$suite/check_decode.py" "$out/branch-model.json"
            )
            ;;
        *) echo "Unknown group: $group" >&2; exit 2 ;;
    esac
done
