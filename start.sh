#!/bin/sh
set -eu
root=$(cd "$(dirname "$0")" && pwd)
runtime="$root/.runtime"
if [ ! -x "$runtime/bin/python" ]; then
    case "$(uname -m)" in
        arm64)
            url=https://files.pythonhosted.org/packages/b7/0b/9487d83adf5b7fd1e20ced33f78adf84cb18239c3d7e91f224cedba46c08/uv-0.9.18-py3-none-macosx_11_0_arm64.whl
            hash=cf33f4146fd97e94cdebe6afc5122208eea8c55b65ca4127f5a5643c9717c8b8 ;;
        x86_64)
            url=https://files.pythonhosted.org/packages/81/b1/b0e5808e05acb54aa118c625d9f7b117df614703b0cbb89d419d03d117f3/uv-0.9.18-py3-none-macosx_10_12_x86_64.whl
            hash=d91abfd2649987996e3778729140c305ef0f6ff5909f55aac35c3c372544a24f ;;
        *) exit 1 ;;
    esac
    stage=$(mktemp -d)
    trap 'rm -rf "$stage"' EXIT
    curl --retry 2 -fsSL "$url" -o "$stage/uv.zip"
    echo "$hash  $stage/uv.zip" | shasum -a 256 -c -
    unzip -jq "$stage/uv.zip" '*/scripts/uv' -d "$stage"
    chmod +x "$stage/uv"
    "$stage/uv" venv --no-config --seed --python 3.12 "$runtime"
fi
"$runtime/bin/python" "$root/scripts/timelapse.py" "$@"
